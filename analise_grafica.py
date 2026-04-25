import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

# Importações do seu projeto
from config import load_config
from src.dataset import MINDDataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from src.news_encoder import NewsEncoder
from src.model import NRMSPlus
from src.lightning_model import NRMSLightning

def gerar_graficos_documentacao():
    print("Carregando o melhor modelo salvo para análise...")
    config = load_config("config.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Carrega os Dados de Validação
    tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name)
    dev_dataset = MINDDataset(config.dev_dir, config, tokenizer, is_train=False)
    dev_loader = DataLoader(dev_dataset, batch_size=config.batch_size, shuffle=False)

    # 2. Reconstrói o modelo com o Checkpoint
    news_encoder = NewsEncoder(config)
    news_encoder.build_cache(dev_dataset.news, tokenizer, device="cuda")
    base_model = NRMSPlus(config, news_encoder)
    base_model.init_users(dev_dataset.num_users)
    
    # Carrega os pesos exatos que o Lightning salvou
    lit_model = NRMSLightning.load_from_checkpoint(
        checkpoint_path="checkpoints/last.ckpt", # Caminho do seu checkpoint
        model=base_model, 
        config=config
    )
    lit_model.eval()
    lit_model.to(device)

    # 3. Coleta as predições (Scores vs Labels reais)
    todas_labels = []
    todos_scores = []
    
    print("Gerando predições para os gráficos (Isso pode levar um minuto)...")
    with torch.no_grad():
        # Vamos pegar apenas os primeiros 50 batches para o gráfico ser rápido
        for i, batch in enumerate(dev_loader):
            if i > 50: break 
            
            scores = lit_model(batch)
            labels = batch["label"]
            
            todos_scores.extend(scores.cpu().numpy())
            todas_labels.extend(labels.cpu().numpy())

    # 4. Usando o PANDAS para estruturar os dados
    df = pd.DataFrame({
        "Score": todos_scores,
        "Clicou": todas_labels
    })
    # Mapeia 0 e 1 para textos bonitos no gráfico
    df["Comportamento"] = df["Clicou"].map({1.0: "Interagiu (Positivo)", 0.0: "Ignorou (Negativo)"})

    # ==========================================
    # GRÁFICO 1: Distribuição de Scores (Seaborn)
    # ==========================================
    plt.figure(figsize=(10, 6))
    sns.histplot(
        data=df, x="Score", hue="Comportamento", 
        kde=True, bins=30, palette=["#e74c3c", "#2ecc71"], alpha=0.6
    )
    plt.title("Distribuição de Confiança do Modelo (Scores)", fontsize=14)
    plt.xlabel("Score calculado pelo Produto Escalar", fontsize=12)
    plt.ylabel("Quantidade de Notícias", fontsize=12)
    plt.savefig("grafico_distribuicao_scores.png", dpi=300, bbox_inches='tight')
    print("Gráfico 1 salvo: grafico_distribuicao_scores.png")

    # ==========================================
    # GRÁFICO 2: Curva ROC (Matplotlib + Sklearn)
    # ==========================================
    fpr, tpr, thresholds = roc_curve(df["Clicou"], df["Score"])
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='#3498db', lw=2, label=f'Curva ROC (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Aleatoriedade (AUC = 0.500)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taxa de Falsos Positivos', fontsize=12)
    plt.ylabel('Taxa de Verdadeiros Positivos', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig("grafico_curva_roc.png", dpi=300, bbox_inches='tight')
    print("Gráfico 2 salvo: grafico_curva_roc.png")

if __name__ == "__main__":
    gerar_graficos_documentacao()
import requests
from bs4 import BeautifulSoup
import pandas as pd
import wandb

def extrair_e_limpar_noticias_cnn(url="https://www.cnnbrasil.com.br/"):
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    resposta = requests.get(url, headers=headers)
    soup = BeautifulSoup(resposta.text, 'html.parser')
    
    noticias_extraidas = []
    todos_os_links = soup.find_all('a')
    
    for link in todos_os_links:
        tag_titulo = link.find(['h2', 'h3'])
        url_materia = link.get('href')
        
        if tag_titulo and url_materia:
            titulo = tag_titulo.text.strip()
            
            # REGRAS DE NEGÓCIO (DATA CLEANING):
            # 1. Tem que ser da CNN
            # 2. Título maior que 30 caracteres (evita nomes de colunistas)
            # 3. Não pode ser apenas a palavra "Ao Vivo" ou categorias soltas
            if "cnnbrasil.com.br" in url_materia and len(titulo) > 30:
                noticias_extraidas.append({
                    'titulo': titulo,
                    'link': url_materia
                })
                
    df = pd.DataFrame(noticias_extraidas).drop_duplicates(subset=['link'])
    return df

def salvar_no_wandb(df):
    # Inicia o projeto no W&B
    # OBS: Se for a primeira vez, o terminal vai pedir para você colar a sua chave da API do W&B
    run = wandb.init(project="recomendacao_noticias", job_type="web_scraping")
    
    # Salva localmente
    arquivo_local = "noticias_cnn_brutas.csv"
    df.to_csv(arquivo_local, index=False)
    
    # Registra como um Artefato
    dataset_artifact = wandb.Artifact(
        name="dataset_cnn_raw", 
        type="dataset",
        description="Noticias extraidas da home da CNN Brasil, filtradas por tamanho de string."
    )
    dataset_artifact.add_file(arquivo_local)
    run.log_artifact(dataset_artifact)
    
    run.finish()
    print("✅ Dataset salvo e versionado no W&B com sucesso!")

# Execução do Pipeline
print("Iniciando extração...")
df_noticias = extrair_e_limpar_noticias_cnn()

print(f"Foram extraídas {len(df_noticias)} notícias válidas.")
print(df_noticias.head())

print("\nEnviando para o Weights & Biases...")
salvar_no_wandb(df_noticias)
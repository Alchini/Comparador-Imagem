# Correlacionador de Imagens (SIFT + FLANN + RANSAC)

Este projeto faz a correlação entre duas imagens para verificar se elas representam **provavelmente o mesmo local**.

Ele utiliza:

- [SIFT](https://docs.opencv.org/) para extração de pontos-chave e descritores
- [FLANN](https://docs.opencv.org/) para matching aproximado entre descritores
- [RANSAC](https://en.wikipedia.org/wiki/Random_sample_consensus) para validação geométrica dos matches (remoção de outliers)

O resultado é uma imagem com as duas fotos lado a lado, com as correspondências válidas desenhadas, além de um veredito no terminal:  
> ✔ Provavelmente é o MESMO local.  
> ✘ Provavelmente NÃO é o mesmo local.

---

## Estrutura do projeto

```text
Comparador-Imagens/
├─ Imagens/
│  ├─ Comparar/   # Coloque aqui as imagens que serão comparadas
│  └─ Resultados/ # Aqui serão salvos os resultados
├─ correlacionador.py  # (por exemplo) arquivo com o código abaixo
└─ README.md
```

O código assume que a pasta Imagens/Comparar está no mesmo nível do diretório onde está o arquivo .py (ajustado via BASE_DIR = os.path.dirname(os.path.dirname(__file__))).
---

Requisitos

> Python 3.8+
> OpenCV (com módulos contrib, para usar SIFT)
> NumPy


## Como usar

- Clone o repositório: git clone [https://github.com/Alchini/Comparador-Imagem.git](https://github.com/Alchini/Comparador-Imagem.git)
- Crie e execute o ambiente virtual:

```bash

python3 -m venv env

source env/bin/activate

pip install -r requierements.txt
```


## Coloque as imagens de teste em Imagens/Comparar

- O script pega automaticamente as duas primeiras imagens (ordenadas por nome) dessa pasta.
- Formatos aceitos: .jpg, .jpeg, .png, .bmp.
- Execute o script:

```bash
python Correlacionador.py
```

- Você verá algo parecido no terminal:

```bash
Correlacionador de imagens (SIFT + FLANN + RANSAC)

Processando...
Total de matches brutos (KNN): 245
Matches bons (Ratio Test): 57
Matches válidos (RANSAC – INLIERS): 14
Imagem salva em: .../Imagens/Resultados/resultado.jpg
✔ Provavelmente é o MESMO local.
Concluído.
```

## Veja o resultado

- Abra Imagens/Resultados/resultado.jpg

- As duas imagens estarão lado a lado com as correspondências desenhadas.

---

# Como funciona

## Pré-processamento
 - As imagens são carregadas em escala de cinza.
 - É aplicado CLAHE (Equalização de Histograma Adaptativa) para melhorar o contraste.

## Extração de features

- É usado o cv2.SIFT_create() para detectar pontos-chave e calcular os descritores.

- Matching com FLANN + Ratio Test

- FLANN faz o knnMatch (k=2) entre descritores das duas imagens.

- É aplicado o Ratio Test (Lowe), com RATIO_TEST = 0.85:

```text
if m.distance < ratio * n.distance:
    aprovados.append(m)
```

## Validação geométrica com RANSAC

- A partir dos matches aprovados pelo Ratio Test, é estimada uma homografia com RANSAC.

- Apenas os matches que respeitam o modelo geométrico são considerados inliers.

## Decisão

- Se o número de inliers for maior ou igual a MIN_INLIERS, o script considera que é provavelmente o mesmo local:

    - MIN_INLIERS = 8


## Visualização

- É gerado um canvas com as duas imagens lado a lado.

- Cada correspondência válida (inlier) é desenhada com:
    - círculos verdes nos pontos correspondentes
    -linha azul ligando os pontos na imagem A e B

## Hiperparâmetros

- Todos os parâmetros principais ficam no topo do arquivo:

  
```text
RATIO_TEST = 0.85       # quão permissivo é o ratio test
MIN_INLIERS = 8         # mínimo de inliers para considerar "mesmo local"
RANSAC_REPROJ_TH = 5.0  # limiar de reprojeção no RANSAC
```

# Quando ajustar?

## RATIO_TEST
- Diminuir (ex.: 0.8 → 0.75 → 0.7)
    - Torna o filtro mais rígido

- Menos matches aprovados, porém mais confiáveis
- Útil se estiver tendo muitos falsos positivos

- Aumentar (ex.: 0.8 → 0.85)
    - Mais matches passam

- Pode ajudar quando houver poucos inliers em pares que você sabe que são do mesmo local

## MIN_INLIERS

- Diminuir (ex.: 8 → 6)
     - Mais fácil o sistema classificar como “mesmo local”

- Útil se muitos pares verdadeiros estiverem sendo rejeitados

- Aumentar (ex.: 8 → 12)
    - Mais difícil aceitar como “mesmo local”

- Útil se pares diferentes estiverem passando como iguais

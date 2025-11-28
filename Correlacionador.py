import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
IMAGENS = os.path.join("Imagens", "Comparar")
RESULTADOS = os.path.join("Imagens", "Resultados")

# Hiperparâmetros
RATIO_TEST = 0.85      # mais permissivo, RANSAC filtra depois
MIN_INLIERS = 8       # mínimo de inliers para considerar mesmo local
RANSAC_REPROJ_TH = 5.0 # limiar de reprojeção do RANSAC


# ------------------ PRÉ-PROCESSAMENTO ------------------

def verificar_e_carregar(caminho_imagem):
    imagem = cv2.imread(caminho_imagem, cv2.IMREAD_GRAYSCALE)
    if imagem is None:
        raise FileNotFoundError(f"Erro ao carregar imagem: {caminho_imagem}")

    # CLAHE para melhorar contraste
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    imagem = clahe.apply(imagem)

    return imagem


# ------------------ EXTRAÇÃO DE FEATURES ------------------

def extrair_descritores(imagem):
    sift = cv2.SIFT_create()
    keypoints, descritores = sift.detectAndCompute(imagem, None)
    return keypoints, descritores


# ------------------ MATCHING ------------------

def encontrar_correspondencias(desc_a, desc_b, ratio=RATIO_TEST):
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=70)

    flann = cv2.FlannBasedMatcher(index_params, search_params)
    pares = flann.knnMatch(desc_a, desc_b, k=2)

    aprovados = []
    for m, n in pares:
        if m.distance < ratio * n.distance:
            aprovados.append(m)

    return pares, aprovados


# ------------------ RANSAC: VALIDAÇÃO GEOMÉTRICA ------------------

def filtrar_por_ransac(kp_a, kp_b, matches_ratio, reproj_th=RANSAC_REPROJ_TH):
    if len(matches_ratio) < 4:
        return []

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches_ratio])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches_ratio])

    H, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, reproj_th)

    if mask is None:
        return []

    inliers = [m for m, valid in zip(matches_ratio, mask.ravel()) if valid]
    return inliers


# ------------------ VISUALIZAÇÃO ------------------

def desenhar_resultado(img_a, kp_a, img_b, kp_b, matches, espessura_linha=2):
    vis_a = cv2.cvtColor(img_a, cv2.COLOR_GRAY2BGR)
    vis_b = cv2.cvtColor(img_b, cv2.COLOR_GRAY2BGR)

    altura = max(vis_a.shape[0], vis_b.shape[0])
    largura = vis_a.shape[1] + vis_b.shape[1]

    canvas = np.zeros((altura, largura, 3), dtype=np.uint8)
    canvas[:vis_a.shape[0], :vis_a.shape[1]] = vis_a
    canvas[:vis_b.shape[0], vis_a.shape[1]:] = vis_b

    desloc_x = vis_a.shape[1]

    for m in matches:
        pt_a = tuple(map(int, kp_a[m.queryIdx].pt))
        pt_b = tuple(map(int, kp_b[m.trainIdx].pt))
        pt_b_desloc = (pt_b[0] + desloc_x, pt_b[1])

        cv2.circle(canvas, pt_a, 4, (0, 255, 0), -1)
        cv2.circle(canvas, pt_b_desloc, 4, (0, 255, 0), -1)
        cv2.line(canvas, pt_a, pt_b_desloc, (255, 0, 0), espessura_linha, cv2.LINE_AA)

    return canvas


# ------------------ PIPELINE PRINCIPAL ------------------

def analisar_pares(caminho_a, caminho_b, destino):
    img_a = verificar_e_carregar(caminho_a)
    img_b = verificar_e_carregar(caminho_b)

    kp_a, desc_a = extrair_descritores(img_a)
    kp_b, desc_b = extrair_descritores(img_b)

    if desc_a is None or desc_b is None:
        raise RuntimeError("Não foi possível extrair descritores de uma das imagens.")

    todos, bons_ratio = encontrar_correspondencias(desc_a, desc_b)
    inliers = filtrar_por_ransac(kp_a, kp_b, bons_ratio)

    print(f"Total de matches brutos (KNN): {len(todos)}")
    print(f"Matches bons (Ratio Test): {len(bons_ratio)}")
    print(f"Matches válidos (RANSAC – INLIERS): {len(inliers)}")

    visualizacao = desenhar_resultado(img_a, kp_a, img_b, kp_b, inliers)

    os.makedirs(os.path.dirname(destino), exist_ok=True)
    cv2.imwrite(destino, visualizacao)

    print("Imagem salva em:", destino)

    if len(inliers) >= MIN_INLIERS:
        print("✔ Provavelmente é o MESMO local.")
    else:
        print("✘ Provavelmente NÃO é o mesmo local.")

    return len(inliers)


# ------------------ UTILITÁRIOS ------------------

def obter_duas_imagens_da_pasta(pasta):
    extensoes = (".jpg", ".jpeg", ".png", ".bmp")
    arquivos = sorted(
        os.path.join(pasta, arq)
        for arq in os.listdir(pasta)
        if arq.lower().endswith(extensoes)
    )

    if len(arquivos) < 2:
        raise FileNotFoundError("É necessário pelo menos duas imagens em Imagens/Comparar")

    return arquivos[0], arquivos[1]


def executar_correlacao():
    print("\nCorrelacionador de imagens (SIFT + FLANN + RANSAC)\n")

    if not os.path.isdir(IMAGENS):
        raise FileNotFoundError("Pasta Imagens/Comparar não encontrada")

    img1, img2 = obter_duas_imagens_da_pasta(IMAGENS)
    destino = os.path.join(RESULTADOS, "resultado.jpg")

    print("Processando...")
    analisar_pares(img1, img2, destino)
    print("Concluído.")


if __name__ == "__main__":
    executar_correlacao()

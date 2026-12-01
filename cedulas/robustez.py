"""Teste de robustez SIMULADO: quanto a acurácia cai em condições ruins de foto.

Aplica degradações controladas às imagens de teste (desfoque, pouca luz, rotação,
dedo cobrindo a nota, nota cortada, compressão JPEG) e mede, para cada nível:
    - acurácia se o app sempre falasse;
    - cobertura (quantas vezes fala) e acurácia quando fala, com o limiar do app.

Não substitui fotos reais de celular: é uma aproximação declarada.

Gera em results/robustez/: robustez.json e robustez.png

Uso:
    python -m cedulas.robustez --pesos modelos/yolo11n.pt
"""

import argparse
import csv
import io
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from cedulas.classes import LIMIAR_CONFIANCA
from cedulas.inferencia import Leitor

COR_DEDO = (224, 172, 140)


def desfoque(img, raio):
    return img.filter(ImageFilter.GaussianBlur(raio))


def pouca_luz(img, fator):
    return ImageEnhance.Brightness(img).enhance(fator)


def rotacao(img, graus):
    return img.rotate(graus, expand=True, fillcolor=(128, 128, 128))


def dedo(img, fracao, rng):
    """Retângulo cor de pele entrando por uma borda, cobrindo `fracao` da área."""
    img = img.copy()
    w, h = img.size
    lado = rng.choice(["esq", "dir", "baixo"])
    if lado == "baixo":
        largura, altura = int(w * 0.25), int(h * min(1, fracao / 0.25))
        x = rng.randint(0, w - largura)
        caixa = (x, h - altura, x + largura, h)
    else:
        largura, altura = int(w * min(1, fracao / 0.4)), int(h * 0.4)
        y = rng.randint(0, h - altura)
        caixa = (0, y, largura, y + altura) if lado == "esq" else (w - largura, y, w, y + altura)
    ImageDraw.Draw(img).rounded_rectangle(caixa, radius=min(largura, altura) // 3, fill=COR_DEDO)
    return img


def cortada(img, fracao_visivel, rng):
    """Só uma parte da nota aparece (enquadramento ruim)."""
    w, h = img.size
    nw = int(w * fracao_visivel)
    x = rng.choice([0, w - nw])
    return img.crop((x, 0, x + nw, h))


def jpeg(img, qualidade):
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=qualidade)
    return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")


# (nome, função, níveis do mais leve ao mais forte, rótulo dos níveis)
DEGRADACOES = [
    ("desfoque", desfoque, [1, 2, 4], "raio {} px"),
    ("pouca luz", pouca_luz, [0.6, 0.4, 0.25], "brilho ×{}"),
    ("rotação", rotacao, [15, 30, 45], "{}°"),
    ("dedo na frente", dedo, [0.1, 0.2, 0.3], "{:.0%} coberto"),
    ("nota cortada", cortada, [0.8, 0.6, 0.4], "{:.0%} visível"),
    ("JPEG ruim", jpeg, [30, 15, 5], "qualidade {}"),
]


def avaliar(leitor, imagens, rotulos, limiar):
    acertos, falou, acertou_falando = 0, 0, 0
    for img, rotulo in zip(imagens, rotulos):
        leitura = leitor.ler(img)
        previsto = max(leitura.probabilidades, key=leitura.probabilidades.get)
        acertos += previsto == rotulo
        if leitura.confianca >= limiar:
            falou += 1
            acertou_falando += previsto == rotulo
    n = len(rotulos)
    return {
        "acuracia": acertos / n,
        "cobertura": falou / n,
        "acuracia_quando_fala": acertou_falando / falou if falou else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pesos", required=True)
    parser.add_argument("--manifest", default="data/processed/manifest.csv")
    parser.add_argument("--limiar", type=float, default=LIMIAR_CONFIANCA)
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--saida", default="results/robustez")
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        linhas = [l for l in csv.DictReader(f) if l["split"] == "test"]
    imagens = [Image.open(l["arquivo"]).convert("RGB") for l in linhas]
    rotulos = [l["classe"] for l in linhas]
    leitor = Leitor(args.pesos, limiar=args.limiar)

    resultados = {"limiar": args.limiar, "n": len(rotulos), "original": avaliar(leitor, imagens, rotulos, args.limiar)}
    print(f"original: {resultados['original']}")
    for nome, funcao, niveis, formato in DEGRADACOES:
        resultados[nome] = []
        for nivel in niveis:
            rng = random.Random(args.semente)
            usa_rng = funcao in (dedo, cortada)
            degradadas = [funcao(img, nivel, rng) if usa_rng else funcao(img, nivel) for img in imagens]
            r = avaliar(leitor, degradadas, rotulos, args.limiar) | {"nivel": formato.format(nivel)}
            resultados[nome].append(r)
            print(f"{nome:<15} {r['nivel']:<16} acurácia={r['acuracia']:.3f}  cobertura={r['cobertura']:.3f}  "
                  f"acurácia quando fala={r['acuracia_quando_fala'] or 0:.3f}")

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "robustez.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False))

    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for nome, *_ in DEGRADACOES:
        xs = [0, 1, 2, 3]
        eixos[0].plot(xs, [resultados["original"]["acuracia"]] + [r["acuracia"] for r in resultados[nome]],
                      marker="o", label=nome)
        eixos[1].plot(xs, [resultados["original"]["acuracia_quando_fala"]]
                      + [r["acuracia_quando_fala"] or float("nan") for r in resultados[nome]], marker="o", label=nome)
    eixos[0].set_title("Acurácia se sempre falasse")
    eixos[1].set_title(f"Acurácia quando fala (limiar {args.limiar})")
    for eixo in eixos:
        eixo.set_xticks([0, 1, 2, 3], ["original", "leve", "médio", "forte"])
        eixo.grid(alpha=0.3)
    eixos[0].set_ylabel("acurácia")
    eixos[0].set_ylim(0, 1.02)
    eixos[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(saida / "robustez.png", dpi=150)
    print(f"Resultados em {saida}/")


if __name__ == "__main__":
    main()

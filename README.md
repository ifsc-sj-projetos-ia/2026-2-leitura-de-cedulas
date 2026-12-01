# Leitor de cédulas para pessoas cegas

A câmera do celular identifica a cédula do Real (R$2 a R$200) e **fala o valor em voz alta**.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ifsc-sj-projetos-ia/2026-2-leitura-de-cedulas/blob/main/notebooks/cedulas_colab.ipynb)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

Projeto Prático de IA — ICD / ADS, IFSC São José, 2026/2.

---

## 1. Problema e motivação

O Brasil tem cerca de 6,5 milhões de pessoas com deficiência visual severa (Censo IBGE 2010). A
segunda família do Real tem marcas táteis e tamanhos diferentes por valor, mas
na prática elas se gastam com o uso, e as diferenças de tamanho são de poucos
milímetros: distinguir uma nota de R$20 de uma de R$50 pelo tato é difícil, e
depender de outra pessoa para conferir o troco expõe a pessoa a erros e golpes.

**O que o sistema faz:** a pessoa aponta o celular para a nota, toca em um botão
grande e ouve "Nota de 50 reais". Se o modelo não estiver confiante, ele diz
que não conseguiu identificar em vez de chutar — **falar um valor errado é pior
do que não falar nada**.

## 2. Dados

| Fonte | Conteúdo | Uso |
|---|---|---|
| [Reconhecedor de Cédulas - Real](https://universe.roboflow.com/anagirelli-alunos-utfpr-edu-br/reconhecedor-de-cedulas-real) (v1, CC BY 4.0) | 2.478 imagens, 7 valores × frente/verso, sem augmentation | treino/val/teste |
| [Reconhecimento de Real](https://universe.roboflow.com/gabriel-pereira-aakjt/reconhecimento-de-real) (v2, CC BY 4.0) | 622 imagens, 7 valores × frente/verso + moedas | treino/val/teste |
| [Brazilian currency](https://universe.roboflow.com/elainesilva/brazilian-currency) (v12, CC BY 4.0) | 1.694 imagens (~565 originais com augmentation ×3), 7 valores + moedas | treino/val/teste |
| [Wikimedia Commons](data/teste_externo/CREDITOS.md) (`data/teste_externo/`, CC BY-SA 4.0 e domínio público) | 33 imagens da 2ª família (frente e verso), outra fonte e outro estilo (scans e fotos de mesa) | **só teste externo** |
| _Fotos próprias de celular_ (`data/proprias/`) | **não coletadas nesta versão** — o código já aceita (ver [protocolo](data/proprias/README.md)) | próximo passo |

Os três datasets são de detecção (caixas) e exportados redimensionados para 640×640 com
"stretch", o que distorce a proporção da nota; o recorte herda essa distorção. As moedas são descartadas.
Licença CC BY 4.0: uso livre com atribuição aos autores (links acima).

**Variável alvo:** 7 classes — `2_reais`, `5_reais`, `10_reais`, `20_reais`, `50_reais`, `100_reais`, `200_reais`.

**Tratamento** (`cedulas/preparar.py`):

1. **Unificação de rótulos** — cada dataset nomeia as classes de um jeito (`R$ 20`, `vinte`, `Real_200`...).
   `normalizar_rotulo()` converte tudo para a classe canônica e descarta moedas/centavos.
2. **Recorte** — datasets de detecção viram classificação recortando cada nota anotada (com 5% de margem;
   caixas < 32 px são descartadas).
3. **Deduplicação** — hash perceptual (dHash 16×16, 256 bits) remove a mesma foto repetida, dentro de um
   dataset ou entre datasets. **Lição aprendida:** a primeira versão usava dHash 8×8 (64 bits), que só capta o
   layout — igual em todas as cédulas. Uma nota de R$100 ficava a 3 bits de uma de R$10, então a deduplicação
   jogava fora fotos legítimas (543 removidas, contra 481 agora) e a checagem de vazamento do teste externo
   descartava 30 de 33 imagens. Com 256 bits, a mesma foto fica a 1–2 bits e fotos diferentes a 6 ou mais
   (limite usado: 5).
4. **Split agrupado e estratificado** (70/15/15) — cópias aumentadas do Roboflow
   (`foto_jpg.rf.<hash>.jpg`) e fotos da mesma cédula física (`n03_...`) ficam sempre
   no mesmo split. Sem isso, o modelo vê "a mesma foto" no treino e no teste e a métrica fica inflada.
5. **Manifest** — `data/processed/manifest.csv` registra origem, fonte, grupo e split de cada imagem.

Resultado: 4.746 recortes de notas → 481 duplicatas removidas → **4.265 imagens**
do Roboflow, mais 31 do teste externo (33 baixadas, 2 removidas por já estarem no treino).

| Classe | Treino | Validação | Teste (Roboflow + externo) |
|---|---|---|---|
| R$2 | 400 | 90 | 86 |
| R$5 | 449 | 96 | 103 |
| R$10 | 382 | 78 | 87 |
| R$20 | 385 | 80 | 92 |
| R$50 | 514 | 104 | 117 |
| R$100 | 618 | 138 | 140 |
| R$200 | 229 | 48 | 60 |
| **Total** | **2.977** | **634** | **685** (654 + 31) |

R$200 é a classe minoritária (nota mais nova e que menos circula).

## 3. Modelo e resultados

Conjunto de teste: 685 imagens nunca vistas no treino (split agrupado), sendo 31 de uma fonte externa.
GPU T4 no Colab, 15 épocas, semente 42.

| Modelo | Ideia | Acurácia | F1 macro | Teste externo (Wikimedia, n=31) |
|---|---|---|---|---|
| Baseline: histograma HSV + regressão logística | só a cor da nota | 80,9% | 0,793 | — |
| **YOLO11n-cls** (fine-tuning, ImageNet) — **usado no app** | CNN leve (~1,6 M parâmetros) | **97,5%** | **0,972** | **96,8%** (30/31) |
| YOLO11s-cls (fine-tuning, ImageNet) | CNN ~3× maior | 97,2% | 0,969 | 93,5% (29/31) |

**Acurácia do YOLO11n por fonte:** Brazilian currency 99,3% (n=149) · Reconhecedor de Cédulas 96,6% (n=442) ·
Reconhecimento de Real 100% (n=63) · Wikimedia 96,8% (n=31).

**Teste externo:** 33 imagens da 2ª família baixadas do [Wikimedia Commons](data/teste_externo/CREDITOS.md)
(licenças CC BY-SA 4.0 e domínio público), escolhidas à mão (fora: 1ª família, recortes parciais, várias notas
na foto). São de outra fonte e outro estilo — majoritariamente scans e fotos de mesa —, por isso entram **só
no teste**. O `preparar.py` remove as que forem a mesma foto de alguma do treino (2 removidas).

**Leitura dos resultados**

- A cor sozinha já acerta 81%, mas a rede neural reduz o erro de 19% para 2,5%: ela usa forma, números e
  desenhos, não só a cor.
- O modelo **generaliza para outra fonte**: 96,8% no Wikimedia, praticamente igual aos 97,5% gerais.
- O YOLO11s não ganhou do YOLO11n (inclusive foi pior no teste externo). Com dados deste tamanho o modelo
  menor basta, e ele é mais rápido — foi o escolhido para o app.
- **Cuidado:** nem o teste externo é igual ao uso real (celular na mão, luz ruim, nota amassada, enquadramento
  ruim). O teste de robustez abaixo simula essas condições; o teste com fotos reais de celular **não foi feito**
  nesta versão (ver limitações).

**Por que classificação e não detecção?** O usuário enquadra uma nota por vez;
classificar a imagem inteira é mais simples, mais rápido e precisa de menos dados.

**Escolhas de augmentation** (`cedulas/treinar.py`): a matiz (`hsv_h`) **não** é alterada,
porque a cor é uma pista forte do valor; espelhamento desligado (nota espelhada não existe);
apagamento aleatório (`erasing`) simula dedos cobrindo a nota; brilho/saturação variam
para simular iluminação.

**Limiar de confiança:** `results/<modelo>/limiar.png` mostra, para cada limiar, quantas
leituras o app fala (cobertura) e a acurácia entre elas. Para o YOLO11n:

| Limiar | Fala um valor em | Acerta quando fala | Erros restantes (de 685) |
|---|---|---|---|
| 0 (sempre fala) | 100% | 97,5% | 17 |
| 0,50 | 99,7% | 97,8% | 15 |
| 0,70 | 98,1% | 98,2% | 12 |
| **0,85 (escolhido)** | **97,2%** | **98,5%** | **10** |
| 0,95 | 95,0% | 98,9% | 7 |

Com 0,85 o app deixa de falar em 2,8% das fotos (pede para tentar de novo) e os erros caem de 17 para 10.
Subir mais rende pouco: vários erros têm confiança ≥ 0,95 (até 0,999) — o modelo erra "com certeza",
o que mostra que o limiar sozinho **não** elimina o risco de falar um valor errado.

**Teste de robustez (simulado)** — `cedulas/robustez.py`. As 685 imagens de teste passam por 6 degradações
em 3 intensidades, e o YOLO11n é avaliado de novo (limiar 0,85). **É uma simulação**, não substitui fotos reais.

<img src="results/robustez/robustez.png" width="760" alt="Acurácia por tipo e intensidade de degradação">

| Degradação | Leve | Médio | Forte |
|---|---|---|---|
| Desfoque (raio 1 / 2 / 4 px) | 96,4% | 92,0% | 82,2% |
| Pouca luz (brilho ×0,6 / ×0,4 / ×0,25) | 97,4% | 97,2% | 91,1% |
| Rotação (15° / 30° / 45°) | 98,4% | 95,3% | 83,8% |
| Dedo na frente (10% / 20% / 30% da nota) | 97,2% | 95,0% | 90,9% |
| Nota cortada (80% / 60% / 40% visível) | 97,4% | 93,9% | 80,0% |
| JPEG ruim (qualidade 30 / 15 / 5) | 97,4% | 95,5% | 63,9% |

_Acurácia se o app sempre falasse; sem degradação: 97,5%. Cobertura e acurácia com limiar em `results/robustez/robustez.json`._

- **Degradações leves e médias quase não afetam o modelo** (≥ 92%), e com o limiar a acurácia quando fala fica
  ≥ 95,9% em todos os casos médios.
- **Pouca luz é onde o limiar funciona melhor:** mesmo com brilho ×0,25 o app fala em 87% das fotos e acerta 98,5%.
- **Casos fortes são perigosos:** com desfoque forte, rotação de 45° ou só 40% da nota visível, o app ainda fala
  em 74–79% das fotos e acerta só ~90%; com JPEG muito ruim, fala em 62% e acerta 76%. O limiar reduz, mas não
  resolve — o modelo continua confiante em imagens ruins.
- **Implicação de projeto:** antes de classificar, checar a qualidade da foto (nitidez, nota inteira no quadro) e
  pedir outra foto quando estiver ruim, em vez de depender só da confiança do modelo.

**Análise de erros** (matrizes em `results/*/matriz_confusao.png`, imagens erradas em `results/*/erros.csv`):

<p>
  <img src="results/yolo11n/matriz_confusao.png" width="380" alt="Matriz de confusão do YOLO11n">
  <img src="results/yolo11n/limiar.png" width="380" alt="Cobertura e acurácia por limiar de confiança">
</p>

- **Baseline (só cor):** os erros seguem a paleta das notas — R$200 → R$2 (11 erros; cinza × azul-acinzentado),
  R$10 → R$200 (11) e R$10 → R$5 (9), R$5 → R$10 (10), R$50 → R$20 (10; laranja × amarelo) e
  R$20 → R$50 (9). A cor é uma pista forte, mas ambígua.
- **YOLO11n:** 17 erros em 685, todos entre as notas de tons frios/arroxeados ou quentes vizinhas:
  **R$200 → R$5** (6, incluindo o único erro no Wikimedia), **R$10 → R$5** (5), **R$5 → R$2** (3),
  R$5 → R$10 (2) e R$50 → R$20 (1). O YOLO11s erra os mesmos pares principais.
- **Os erros se concentram:** 15 dos 17 vêm do dataset _Reconhecedor de Cédulas_ e aparecem em blocos de
  arquivos vizinhos (5 erros de R$200 em `…_000264`–`…_000272`; 3 de R$5 em `…_000587`–`…_000589`, todos com
  confiança ≥ 0,998) — provavelmente a mesma sessão de fotos (mesma nota, luz ou fundo). O modelo falha em
  _tipos_ de foto, não num valor de nota em geral.
- **Próximo passo:** mais fotos de R$200 e R$5 em condições variadas e abrir as
  imagens do `erros.csv` para ver se são versos, recortes parciais ou fotos escuras.

## 4. Como executar

### Opção A — Google Colab (recomendado, tem GPU)

Clique no botão "Abrir no Colab" acima e execute as células em ordem. O notebook faz tudo:
download, preparação, baseline, treino, avaliação e abre a demo com link para o celular.

### Opção B — Local

```bash
git clone https://github.com/ifsc-sj-projetos-ia/2026-2-leitura-de-cedulas.git
cd 2026-2-leitura-de-cedulas
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export ROBOFLOW_API_KEY=...                 # https://app.roboflow.com/settings/api
python -m cedulas.baixar_roboflow           # -> data/raw/
python -m cedulas.preparar                  # -> data/processed/
python -m cedulas.baseline                  # -> results/baseline/
python -m cedulas.treinar --nome yolo11n    # -> modelos/yolo11n.pt  (lento sem GPU)
python -m cedulas.avaliar --pesos modelos/yolo11n.pt --nome yolo11n
python -m cedulas.robustez --pesos modelos/yolo11n.pt   # -> results/robustez/
python -m cedulas.app --pesos modelos/yolo11n.pt --compartilhar
pytest                                      # testes de rótulos e do split
```

### Demo no celular

`--compartilhar` gera um link `https://….gradio.live`. Abra no celular, toque em
**Foto da nota** (abre a câmera traseira), fotografe e toque em **Identificar nota**.
A voz é sintetizada pelo próprio navegador (pt-BR). Se o iPhone não falar na primeira
vez, toque em **Repetir áudio** (o Safari exige um toque para liberar o som).

## 5. Estrutura

```
cedulas/
  classes.py          classes, normalização de rótulos, frase falada, limiar
  baixar_roboflow.py  download dos datasets (configs/datasets.yaml)
  preparar.py         recorte, deduplicação, split agrupado, manifest
  baseline.py         histograma HSV + regressão logística
  treinar.py          fine-tuning YOLO11-cls
  avaliar.py          métricas, matriz de confusão, curva de limiar, erros
  robustez.py         teste de robustez simulado (desfoque, luz, rotação, oclusão, corte, JPEG)
  inferencia.py       carrega o modelo e lê uma imagem
  app.py              demo Gradio com voz
configs/datasets.yaml
data/proprias/        protocolo para coletar fotos de celular (próximo passo)
data/teste_externo/   31+2 imagens do Wikimedia Commons, só teste (créditos em CREDITOS.md)
docs/relatorio.md     escopo, requisitos e análise ética
notebooks/            notebook do Colab
modelos/              pesos treinados (não versionados)
results/              métricas e gráficos de cada experimento
tests/
```

## 6. Ética e limitações

Resumo — detalhes em [docs/relatorio.md](docs/relatorio.md):

- **Não detecta notas falsas.** Só diz o valor.
- Dados públicos têm viés para notas novas, bem iluminadas e fundo limpo; notas gastas,
  rasgadas e a primeira família do Real são sub-representadas.
- Erro silencioso é o pior caso: por isso o limiar de confiança e a resposta "não consegui identificar".
- **Não foi testado com fotos reais de celular em uso** (nota na mão, luz ruim, nota amassada). O teste externo
  usa outra fonte, mas são scans e fotos de mesa; o teste de robustez é simulado.
- Não foi testado com usuários cegos.

## 7. Próximos passos

- **Coletar fotos de celular** seguindo o [protocolo](data/proprias/README.md) e medir a acurácia nelas
  (o `preparar.py` já aceita `--proprias-so-teste`).
- Testes com pessoas cegas (ex.: associações locais) para validar o fluxo de uso.
- Modo contínuo (lê sozinho enquanto a câmera está aberta, sem precisar tocar em botões).
- Exportar para TFLite/ONNX e rodar 100% offline no celular.
- Classe "não é nota" para evitar leituras de outros objetos.
- Checagem de qualidade da foto (desfoque, nota cortada) antes de classificar, motivada pelo teste de robustez.

## Licença

Código sob [MIT](LICENSE). Os datasets do Roboflow seguem as licenças dos respectivos autores (ver tabela de dados).

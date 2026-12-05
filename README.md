# Repositório Final - Metodologia e Resultados Experimentais (TG III)

Este diretório consolida a versão final, auditada e reproduzível dos códigos e artefatos experimentais desenvolvidos no Trabalho de Graduação III.

A estrutura está rigorosamente particionada em **7 etapas metodológicas**, com espelhamento direto entre scripts de execução (`SCRIPTS/`) e resultados obtidos (`RESULTADOS/`).

O repositório contém apenas a pasta script, sendo necessário baixá-la e colocar em uma pasta contendo a estrutura mostrada abaixo. Os dados de entrada (LJSpeech e Wavefake) deverão ser baixados pelos links:
    LJSpeech: https://keithito.com/LJ-Speech-Dataset/
    Wavefake: https://zenodo.org/records/4904579

---

## Estrutura do Diretório

```text
Raiz do projeto/
├── data/
│   ├── lj_speech/
│   └── wavefake/
├── SCRIPTS/
│   ├── 01_fundacao_dados_e_alinhamento/
│   ├── 02_extracao_caracteristicas_274d/
│   ├── 03_modelo_neural_bilstm/
│   ├── 04_baselines_e_analise_estatistica/
│   ├── 05_diagnostico_artefatos_e_hipoteses/
│   ├── 06_auditoria_dados_e_integridade/
│   └── 07_robustez_canal_degradacao/
└── RESULTADOS/
    ├── 01_fundacao_dados_e_alinhamento/
    ├── 02_extracao_caracteristicas_274d/
    ├── 03_modelo_neural_bilstm/
    ├── 04_baselines_e_analise_estatistica/
    ├── 05_diagnostico_artefatos_e_hipoteses/
    ├── 06_auditoria_dados_e_integridade/
    └── 07_robustez_canal_degradacao/
```

---

## 1. Fundação de Dados e Alinhamento Fonético

### Scripts (`SCRIPTS/01_fundacao_dados_e_alinhamento/`)
- `split_treino_val_teste.py`: Particionamento estratificado 70/10/20 agrupado por `stem` fonético (vazamento zero).
- `00_realinhar_mfa_vocoders.py`: Orquestração do alinhamento forçado via Montreal Forced Aligner (MFA).
- `validar_alinhamento_vocoders.py`: Validação matemática de invariância dos limites temporais dos fonemas entre vocoders e áudios reais.
- `prepare_mfa_data.py`: Geração das transcrições normalizadas e arquivos de texto para o LJSpeech original.
- `prepare_wavefake_mfa.py`: Geração das transcrições para os vocoders do WaveFake.

### Resultados (`RESULTADOS/01_fundacao_dados_e_alinhamento/`)
- `split/split_indices_70_10_20.npz`: Índices canônicos de treino (36.632), validação (5.236) e teste (10.468).
- `split/resumo_split.json` & `relatorio_split_70_10_20.md`: Auditoria estatística e distribuição de classes/stems.
- `split/scaler_treino_split.joblib`: Scaler RobustScaler ajustado estritamente sobre a partição de treino.
- `alinhamento_mfa_validacao/metricas_alinhamento_mfa.json`: Erro absoluto médio de alinhamento ($\text{MAE} = 0,000000\text{ s}$).
- `alinhamento_mfa_validacao/grafico_*.png`: Gráficos de distribuição de duração e correlação temporal dos fonemas.

---

## 2. Extração de Características e Sharding 274D (Pipeline Featurize)

### Scripts (`SCRIPTS/02_extracao_caracteristicas_274d/`)
- `featurize.py`: Módulo central de extração acústica canônica em 274 dimensões (142 Base + 33 CMS + 99 Delta) abrangendo 5 famílias (Wavelet, Glotal, Formantes, MFCC, LFCC) sob condições Segmental, VAD e Global.
- `extrair_shards_featurize.py`: Extração massiva e persistência atômica em lotes (shards `.npy`).

### Resultados (`RESULTADOS/02_extracao_caracteristicas_274d/`)
- Subpastas `segmental/`, `vad/`, `global/`:
  - `metadata.csv`: Metadados completos dos 52.336 áudios (duração, contagem de fonemas/frames, NaNs).
  - `metadados_tensor.json`: Especificação dimensional, formato de ponto flutuante (float32) e nomes das colunas.
  - `shards/`: Shards binários `.npy` contendo as matrizes de atributos por enunciado.

---

## 3. Modelo Neural Principal (BiLSTM + Atenção) e Fila de Treinamento

### Scripts (`SCRIPTS/03_modelo_neural_bilstm/`)
- `treinar_bilstm_featurize.py`: Arquitetura BiLSTM 2x96 com `MaskedBatchNorm1d`, `pack_padded_sequence` para comprimentos variáveis, auto-atenção temporal mascarada (64), Balanced Focal Loss, calibração de $\theta$ com especificidade $\ge 95\%$ na validação, e suporte completo a ablações.
- `run_ablation_queue.ps1`: Automação da 1ª bateria de ablações (`base`, `base_delta`, `no_vf`, `base_cms`, `pool_mean`).
- `run_ablation_queue_part2.ps1`: Automação da 2ª bateria de ablações (`only_lfcc`, `no_lfcc`, `only_glottal`, `no_glottal`, `no_std`).

### Resultados (`RESULTADOS/03_modelo_neural_bilstm/`)
- `summary.csv`: Tabela consolidada com todas as 72 runs (AUC, EER, acerto por vocoder, épocas, perdas).
- `summary_*.csv`: Resumos por família/configuração de ablação.
- `logs/`: Logs de terminal com o rastreamento época por época do treinamento.
- `runs/`: Checkpoints salvos dos modelos (`model.pt`), métricas de validação, histórico de convergência (`train_history.json`) e predições no conjunto de teste (`test_predictions.npz`).

---

## 4. Baselines e Análises Estatísticas Comparativas

### Scripts (`SCRIPTS/04_baselines_e_analise_estatistica/`)
- `baselines_sem_rede.py`: Regressão Logística, Random Forest (500 árvores com `balanced_subsample`) e MLP Tabular (128 $\to$ 64) sobre os vetores estáticos $[\mu, \sigma]$ (284D).
- `bootstrap_pareado_ablacoes.py`: Inferência estatística pareada por stem ($B=2.000$) entre ablações (`all` vs `base`, `all` vs `base_delta`, etc.).
- `analise_piso_theta.py`: Análise da grade de calibração de limiar $\theta$ na validação em todos os 72 modelos salvos.
- `length_baseline.py`: Baseline trivial baseado em duração de enunciado.
- `compare_conditions.py`: Comparação pareada entre Segmental, VAD e Global.

### Resultados (`RESULTADOS/04_baselines_e_analise_estatistica/`)
- `baselines_sem_rede_results.json`: Métricas dos classificadores clássicos (LogReg, RF, MLP) em ambas as condições.
- `bootstrap_pareado_ablacoes_results.json`: Intervalos de confiança de 95% para $\Delta\text{AUC}$ e $p$-valores exatos.
- `analise_piso_theta_results.json`: Frequência de saturação no piso de limiar ($0.10$ vs $0.01$).
- `task_bootstrap_stems_conditions.json` & `task_bootstrap_lfcc_filtrado.json`: Bootstraps pareados adicionais.

---

## 5. Diagnóstico de Artefatos, Atalhos e Análise de Hipóteses Forenses

### Scripts (`SCRIPTS/05_diagnostico_artefatos_e_hipoteses/`)
- `exp1_auc_univariado_e_familias.py`: AUC univariado dos 142 atributos base e desempenho isolado por família acústica.
- `exp2_estatisticas_silencio_inicial.py`: Duração e energia do silêncio inicial pós-alinhamento.
- `exp3_teste_silencio_global.py`: Teste de discriminação exclusivamente em quadros inativos (silêncio).
- `exp4_teste_atalho_waveglow.py`: Análise de atalhos em WaveGlow via DC, pico e ruído residual.
- `task1_direcao_tamanho_efeito.py`: Tamanho de efeito não-paramétrico (Cliff's Delta) por atributo.
- `task2_perturbacao_dc_e_distribuicao.py`: Perturbação de componente contínua e análise de bits.
- `task3_analise_banda_e_filtro4khz.py`: Análise de discriminação em sub-bandas e passa-baixa 4 kHz.
- `task_exp1_filtros_bilstm.py`: Re-extração e teste da BiLSTM sob filtragens (PB 4k, PA 4k, PB 6k).
- `task_exp2_lfcc_filtrado_treino_teste.py`: Re-treinamento e avaliação de modelos tabulares em áudio filtrado.
- `task_exp3_leave_one_vocoder_out.py`: Generalização cruzada Leave-One-Vocoder-Out (LOVO).
- `task_exp3_lovo_hifigan_scores.py`: Escores pareados do fold LOVO HiFi-GAN.
- `task_exp4_paired_bootstrap_delta_auc.py`: Queda pareada ($\Delta\text{AUC}$) banda plena vs filtrada.
- `task_exp5_piso_real_sem_cascata.py`: Piso de energia residual sem distorção de cascata.

### Resultados (`RESULTADOS/05_diagnostico_artefatos_e_hipoteses/`)
- Contém todos os 17 arquivos JSON e CSV resultantes dos testes de hipótese e ablações forenses.

---

## 6. Auditoria de Dados e Testes de Integridade Numérica

### Scripts (`SCRIPTS/06_auditoria_dados_e_integridade/`)
- `audit_nan_granular.py` & `auditoria_nan_corpus_completo.py`: Auditoria pericial da incidência de NaNs glotais por coluna e capítulo.
- `medir_piso_ruido_e_nan_glotal.py`: Medição de ruído residual RMS e percentis.
- `teste_independente_50_palavras.py`: Teste cego independente comparando duas implementações numéricas ($\Delta \le 10^{-5}$).
- `test_mask_padding_invariance.py`: Prova matemática de invariância das camadas neurais a zero-padding.
- `inspect_16_missing.py`: Rastreamento da causa exata dos 16 áudios excluídos pelo parser de aspas.
- `test_suite_cms_check.py`, `test_segment_slicing_and_vad_mapping.py`, `verificar_hnr_praat.py`: Testes unitários do pipeline.

### Resultados (`RESULTADOS/06_auditoria_dados_e_integridade/`)
- `audit_nan_granular_results.json`: Distribuição de NaNs por coluna glotal, formante e capítulos (LJ001..LJ050).
- `auditoria_nans_corpus_completo.json`: Taxa consolidada de NaNs no corpus de 52.336 enunciados.
- `resultado_piso_ruido_silencio.json`: Piso de ruído medido nos segmentos silenciados.

---

## 7. Estudos de Robustez a Canal e Degradações Reais

### Scripts (`SCRIPTS/07_robustez_canal_degradacao/`)
- `aplicar_degradacao_opus_whatsapp.py`: Aplicação de compressão Opus e transcodificação.
- `avaliar_bilstm_opus.py`: Avaliação da rede treinada sob canal Opus.


### Resultados (`RESULTADOS/07_robustez_canal_degradacao/`)
- `bilstm_opus/`: Métricas (`metricas_bilstm_opus.json`), predições detalhadas (`predicoes_opus_detalhadas.csv`), relatório e tensor de teste.



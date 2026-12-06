# Questões para Investigação

Cada ponto abaixo precisa de uma **pesquisa real** e de um **veredicto claro** (Sim / Não / Alternativa) com justificação da literatura para fecharmos as decisões técnicas e o relatório.

---

## 1. Limiares de Homologia (MMseqs2)

* O limiar mais baixo de **30% de identidade** chega para garantir que estamos a testar famílias realmente distintas, ou devemos testar algum limiar diferente (ex: 25% ou 40%)?
  * **Veredicto:** **Sim, 30% de identidade é o limiar mais adequado** (não é necessário baixar para 25% nem substituir por 40%).
  * **Justificação:** Em bioinformática estrutural, a faixa dos ~20–35% corresponde à *twilight zone* de homologia de sequência [Rost, 1999], onde a identidade de sequência deixa de garantir conservação estrutural/funcional direta. Separar treino e teste a **30%** já obriga os modelos a generalizar para famílias remotas. Testar 40% seria menos rigoroso (e já temos 70% e 50% para a curva de degradação); baixar para 25% num dataset de 634 sequências colapsaria ainda mais os clusters em componentes gigantes, agravando o desequilíbrio entre *folds* sem ganho metodológico.
* O que está exatamente dentro do maior cluster aos 30% (~158 enzimas)? É biologicamente aceitável mantê-lo inteiro ou faz sentido analisar que subfamílias estão lá dentro?
  * **Veredicto:** **Manter o cluster inteiro na validação (nunca partir), mas reportar explicitamente a sua composição e o impacto nos *folds*.**
  * **Justificação:** No dataset final (`cluster_id_30 == 69`), este cluster agrega **157 sequências, todas positivas para PET** (49,5% dos positivos), correspondendo ao grande clado canónico de cutinases e PETases bacterianas (*IsPETase*, *LCC*, *TfCut2* e homólogos de Actinobacteria/Proteobacteria). Partir este cluster entre treino e teste violaria o princípio do *homology-reduced splitting* e introduziria fuga de informação (*data leakage*). Mantê-lo intacto e assumir o consequente desequilíbrio entre *folds* (Fold 1 com 71,6% positivos vs. Fold 3 com 28,9% positivos) é a postura metodologicamente correta.

---

## 2. Features Biológicas (`src/features.py`)

Atualmente extraímos features bioquímicas da sequência primária (originalmente 142: AAC global, propriedades físico-químicas, composição regional N/core/C, cisteínas, janela `GxSxG` e dipeptídeos em alfabeto reduzido).

* Quais destas features têm **realmente** suporte na literatura de PETases/cutinases e quais são ruído que devemos remover?
  * **Veredicto:** **Manter 86 features (Bloco 2)** e **remover 56 features** (20 AAC globais + 36 dipeptídeos em alfabeto reduzido).
  * **Justificação biológica e experimental:**
    * **Com suporte forte na literatura:**
      1. **Cisteínas (contagem, paridade e espaçamento):** todas as hidrolases ativas em PET partilham uma ponte dissulfeto conservada perto do C-terminal (ex.: Cys273-Cys289 na *IsPETase*), e as PETases de Tipo II têm uma segunda ponte exclusiva junto ao sítio ativo (Cys203-Cys239) essencial para a estabilidade térmica e integridade da fenda catalítica. A remoção desta ponte (C203A/C239A) faz a $T_m$ cair de 46,8 °C para 33,6 °C e reduz drasticamente a atividade [Joo et al., 2018; Austin et al., 2018].
      2. **Janela ±10 do motivo `GxSxG`:** capta o ambiente hidrofóbico e aromático em redor da serina catalítica (Ser160), refletindo a topologia da fenda [Joo et al., 2018; Austin et al., 2018].
      3. **Composição regional (N-terminal, core e C-terminal):** distingue padrões locais que se perdem na média global, incluindo a distribuição regional de aromáticos (W, Y, F) e sinais específicos na região N-terminal [Joo et al., 2018].
      4. **Propriedades físico-químicas globais (pI, carga a pH 7,0, GRAVY e aromaticidade):** refletem a polarização de carga de superfície (ex.: pI 9,6 na *IsPETase* vs. pI 6,3 na *TfCut2*) e a afinidade hidrofóbica/aromática necessária para interagir com o polímero [Austin et al., 2018].
    * **Removidas por redundância / falta de suporte:** as **20 features de composição global (AAC)** são matematicamente redundantes com a composição regional (e a sua remoção melhorou a Logistic Regression aos 30% de identidade). Os **36 dipeptídeos em alfabeto reduzido** não têm suporte específico na literatura de PETases e, na ablação de três blocos aos 30% de identidade, o ganho que trazem fica dentro do ruído e é inconsistente entre modelos (Bloco 3 com dipeptídeos: F1 médio 0.6759 / ROC-AUC médio 0.8459; Bloco 2 sem eles: 0.6586 / 0.8476 — melhor ROC-AUC médio e melhor F1 no SVM). Foram removidos por parcimónia e falta de suporte biológico, não por uma perda de desempenho medida.

* Que **outras features biológicas** (extraíveis apenas da sequência primária) faltam aqui e fazem diferença comprovada para degradar PET?
  * **Veredicto:** **Não adicionar mais descritores manuais de sequência; cobrir a lacuna com embeddings ESM-2.**
  * **Justificação:** Os principais determinantes estruturais adicionais identificados na literatura dependem de geometria 3D e substituições pontuais exatas difíceis de codificar sem alinhamento estrutural: a largura da fenda do sítio ativo (substituição de Phe209/Phe249 por Ser238 na *IsPETase*, reduzindo impedimento estérico), o *loop* estendido na região $\beta 8$-$\alpha 6$ com três resíduos adicionais (Asn244, Ser245, Asn246) que forma os subsítios IIb/IIc, e a orientação espacial dos resíduos aromáticos de $\pi$-$\pi$ stacking (Tyr87, Trp185, Trp159) [Joo et al., 2018; Austin et al., 2018]. É precisamente por isto que os embeddings congelados do modelo de linguagem proteica ESM-2 superam as features manuais aos 30% de identidade.

* O motivo `GxSxG` aparece também em esterases normais (`EC 3.1.1.*`). Que variações específicas à volta desse motivo (ou da tríade `Ser-His-Asp`) distinguem melhor uma PETase de uma esterase comum?
  * **Veredicto:** **Substituição por Triptofano na posição X1 (`Trp159`) e enriquecimento aromático/hidrofóbico na janela local.**
  * **Justificação:** No motivo conservado `Gly-X1-Ser-X2-Gly` (*lipase box*), que aloja a serina nucleofílica (Ser160) da tríade Ser-His-Asp, a posição X1 é habitualmente ocupada por Histidina ou Fenilalanina em lipases e cutinases convencionais de Tipo I. Nas PETases como a *IsPETase*, essa posição é ocupada por um Triptofano (`Trp159`), que estende a superfície hidrofóbica adjacente ao sítio ativo e participa diretamente em interações de $\pi$-$\pi$ stacking com o anel benzénico do PET [Joo et al., 2018; Austin et al., 2018].

---

## 3. Qualidade dos Negativos (`EC 3.1.1.*`) & Tratamento de Sequências

* Usar hidrolases `EC 3.1.1.*` microbianas da UniProt Swiss-Prot (sem estarem no PAZy) é um controlo negativo suficientemente rigoroso, ou há risco real de muitas delas serem cutinases ativas em PET que apenas nunca foram testadas?
  * **Veredicto:** **Sim, é o controlo negativo mais rigoroso disponível, mas deve ser assumido explicitamente como controlo negativo putativo.**
  * **Justificação:** Escolher enzimas da mesma superfamília ($\alpha/\beta$-hidrolases com tríade Ser-His-Asp e motivo `GxSxG`) evita atalhos triviais de dobramento ou função geral, forçando o modelo a aprender especificidade para poliésteres; contudo, como a ausência no PAZy não comprova inatividade experimental em PET, algumas cutinases/esterases homólogas podem representar falsos negativos de anotação e devem ser discutidas como controlos negativos putativos.
* Remover a Metionina inicial (`M`) em todas as sequências é aceitável como uniformização, ou pode apagar algum sinal biológico importante em alguma família específica?
  * **Veredicto:** **Sim, é aceitável e metodologicamente necessário.**
  * **Justificação:** A Metionina inicial corresponde apenas ao codão de iniciação traducional e é frequentemente removida in vivo durante o processamento pós-traducional ou clivada em conjunto com o péptido-sinal. No dataset bruto, cerca de 30% das entradas do PAZy surgiam já sem `M` inicial (construtos maduros ou cristalizados) face a menos de 1% na UniProt. Retirar o `M` inicial uniformemente em todas as sequências não apaga sinal catalítico e elimina um atalho artificial de origem da base de dados.
* Devemos tentar prever e remover **péptidos-sinal N-terminais** (para comparar só sequências maduras), ou manter as sequências inteiras e assumir isso como limitação?
  * **Veredicto:** **Manter as sequências inteiras (harmonizadas) e assumir a heterogeneidade de pré-processamento como limitação controlada.**
  * **Justificação:** Como as PETases atuam sobre polímeros sólidos extracelulares, possuem péptidos-sinal N-terminais (ex.: Met1-Ala33 na *IsPETase*) direcionados para secreção [Joo et al., 2018]. Em vez de introduzir ruído com ferramentas externas de predição de clivagem, harmonizámos o conjunto de controlos negativos da UniProt através de amostragem estratificada que prioriza enzimas secretadas (`is_secreted == 1`). Desta forma, a composição dos primeiros 60 aminoácidos não funciona como atalho trivial entre enzimas secretadas e intracelulares, mas capta diferenças específicas nos péptidos-sinal e na região N-terminal madura dentro do grupo de hidrolases extracelulares.

---

## 4. Interpretação & Extensões Finais

* Dos erros que o modelo comete aos 30% de identidade, que características biológicas têm as PETases que ele falha?
  * **Veredicto:** **Os erros partilhados (28 falsos negativos) concentram-se em linhagens divergentes (arqueias e metagenomas) e em enzimas com atividade secundária/promíscua em PET.**
  * **Justificação:** Aos 30% de identidade, o *recall* de ambos os modelos fica próximo de ~0,70, refletindo a dificuldade em generalizar para famílias raras fora do clado canónico. Na análise de `06_biological_interpretation.ipynb`, os falsos negativos comuns incluem entradas arqueanas e metagenómicas (ex.: `PET46`, `204`, `211`) — com arquiteturas de tampa (*lid*) e composição de superfície distintas das cutinases bacterianas — bem como enzimas cuja atividade principal é noutro substrato e que exibem apenas atividade secundária em PET.
* Para o estudo bónus (*zero-shot* noutros plásticos usando o modelo de PET), faz sentido biológico esperar melhor transferência para **PBAT/PEF** (aromáticos/cíclicos) do que para **PLA/PBS** (alifáticos)?
  * **Veredicto:** **Sim, faz total sentido químico e biológico — e os resultados do ESM-2 SVM confirmam exatamente essa hierarquia.**
  * **Justificação:** A ligação produtiva do PET depende fortemente de interações hidrofóbicas e de $\pi$-$\pi$ stacking com o anel aromático de tereftalato (`Trp159`, `Trp185`, `Tyr87`). Poliésteres aromáticos ou semi-aromáticos (**PBAT**, **PEF**) partilham esta geometria rígida e são frequentemente hidrolisados pelas mesmas famílias enzimáticas, ao passo que poliésteres alifáticos (**PLA**, **PBS**) são flexíveis e sem anéis aromáticos, e os poliuretanos (**PUR**) envolvem ligações uretano quimicamente distintas. No `08_cross_polymer_zeroshot.ipynb`, o ESM-2 SVM reproduz exatamente esta ordem química: **36,36%** (4/11) em aromáticos/semi-aromáticos > **18,60%** (8/43) em alifáticos > **0,00%** (0/37) em PUR.

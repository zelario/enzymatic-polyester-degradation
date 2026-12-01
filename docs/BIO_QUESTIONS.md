# Questões para Investigação 

Cada ponto abaixo precisa de uma **pesquisa real** e de um **veredicto claro** (Sim / Não / Alternativa) com justificação da literatura para fecharmos as decisões técnicas e o relatório.

---

## 1. Limiares de Homologia (MMseqs2)
* **Veredicto pedido:** O limiar mais baixo de **30% de identidade** chega para garantir que estamos a testar famílias realmente distintas, ou devemos testar algum limiar diferente (ex: 25% ou 40%)?
* **Veredicto pedido:** O que está exatamente dentro do maior cluster aos 30% (~159 enzimas)? É biologicamente aceitável mantê-lo inteiro ou faz sentido analisar que subfamílias estão lá dentro?

## 2. Features Biológicas (`src/features.py`)
Atualmente extraímos **142 features** (AAC, propriedades físico-químicas, composição regional N/core/C, cisteínas, janela `GxSxG` e dipeptídeos em alfabeto reduzido).
* **Veredicto pedido:** Quais destas features têm **realmente** suporte na literatura de PETases/cutinases e quais são ruído que devemos remover?
* **Veredicto pedido:** Que **outras features biológicas** (extraíveis apenas da sequência primária) faltam aqui e fazem diferença comprovada para degradar PET?
* **Veredicto pedido:** O motivo `GxSxG` aparece também em esterases normais (`EC 3.1.1.*`). Que variações específicas à volta desse motivo (ou da tríade `Ser-His-Asp`) distinguem melhor uma PETase de uma esterase comum?

## 3. Qualidade dos Negativos (`EC 3.1.1.*`) & Tratamento de Sequências
* **Veredicto pedido:** Usar hidrolases `EC 3.1.1.*` microbianas da UniProt Swiss-Prot (sem estarem no PAZy) é um controlo negativo suficientemente rigoroso, ou há risco real de muitas delas serem cutinases ativas em PET que apenas nunca foram testadas?
* **Veredicto pedido:** Remover a Metionina inicial (`M`) em todas as sequências é aceitável como uniformização, ou pode apagar algum sinal biológico importante em alguma família específica?
* **Veredicto pedido:** Devemos tentar prever e remover **péptidos-sinal N-terminais** (para comparar só sequências maduras), ou manter as sequências inteiras e assumir isso como limitação?

## 4. Interpretação & Extensões Finais
* **Veredicto pedido:** Dos erros que o modelo comete aos 30% de identidade, que características biológicas têm as PETases que ele falha?
* **Veredicto pedido:** Para o estudo bónus (*zero-shot* noutros plásticos usando o modelo de PET), faz sentido biológico esperar melhor transferência para **PBAT/PEF** (aromáticos/cíclicos) do que para **PLA/PBS** (alifáticos)?

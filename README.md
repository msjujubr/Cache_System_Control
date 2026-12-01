# Simulador de Controle da Ocupação de Memória em Cache

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Controle de Sistemas](https://img.shields.io/badge/Controle%20de%20Sistemas-Malha%20Fechada-2E8B57?style=for-the-badge)
![Controladores](https://img.shields.io/badge/Controladores-P%20%7C%20PI%20%7C%20PD%20%7C%20PID-6A5ACD?style=for-the-badge)
![Simulação](https://img.shields.io/badge/Simula%C3%A7%C3%A3o-Sistemas%20Din%C3%A2micos-FF8C00?style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![Tkinter](https://img.shields.io/badge/Interface%20Gr%C3%A1fica-Tkinter-4479A1?style=for-the-badge)

Projeto desenvolvido para a **Modelagem e Controle da Ocupação de Memória em um Sistema de Cache**. O sistema simula a ocupação de um cache em memória RAM e utiliza controladores P, PI, PD ou PID para ajustar a taxa de remoção de dados, mantendo a ocupação próxima de um valor de referência mesmo diante de uma perturbação na taxa de entrada.

O projeto possui duas formas de execução:

- **Interface gráfica:** permite acompanhar a simulação em tempo real, alterar o controlador e editar parâmetros.
- **Análise numérica:** executa os quatro controladores com os parâmetros padrão, calcula métricas de desempenho e gera gráficos e uma tabela comparativa.

A análise, com o relatório final, se encontra [aqui](doc/)
## Estrutura do projeto


```text
.
├── data/                       # Gráficos e tabelas 
├── doc/                        # Documentos e materiais 
├── src/
│   ├── interface.py            # Interface gráfica 
│   └── main.py                 # Modelo e análises
├── .gitignore
└── README.md
```

A pasta `data/` é criada automaticamente pelo modo de análise caso ainda não exista. Os arquivos gerados são salvos nela quando o programa é executado a partir da raiz do projeto.

## Modelo do sistema

O sistema representa um servidor que armazena temporariamente objetos em um cache. A ocupação varia conforme a diferença entre a taxa de entrada de dados e a taxa efetiva de remoção.

O balanço de ocupação é:

$$\frac{dq(t)}{dt}=a(t)-e(t),$$

em que:

- $q(t)$: ocupação atual do cache, em MB;
- $a(t)$: taxa de entrada de dados, em MB/s;
- $e(t)$: taxa efetiva de remoção, em MB/s;
- $e_c(t)$: taxa de remoção solicitada pelo controlador, em MB/s.

A taxa efetiva de remoção não acompanha instantaneamente o comando. Sua dinâmica é aproximada por um sistema de primeira ordem:

$$\tau_e\frac{de(t)}{dt}+e(t)=e_c(t),$$

com constante de tempo $\tau_e=2\,s$. O comando de remoção é limitado à faixa configurada, de 0 a 300 MB/s no cenário padrão.

Para representar a redução da ocupação, o modelo também utiliza a variável incremental:

$$x(t)=q_{init}-q(t), \qquad u(t)=e_c(t)-e_{nom}.$$

A função de transferência incremental considerada é:

$$G(s)=\frac{X(s)}{U(s)}=\frac{1}{s(\tau_e s+1)}.$$

O controlador deve levar a redução da ocupação de 0 MB para 2.000 MB. Como a ocupação inicial é de 6.000 MB, isso corresponde a uma referência de **4.000 MB ocupados** no cache.

### Parâmetros do cenário padrão

| Parâmetro | Valor | Descrição |
|---|---:|---|
| Capacidade máxima | 8.192 MB | Limite físico de ocupação do cache |
| Ocupação inicial | 6.000 MB | Valor de $q(0)$ |
| Ocupação de referência | 4.000 MB | Valor desejado de $q(t)$ |
| Redução de referência | 2.000 MB | Valor desejado de $x(t)$ |
| Entrada nominal | 100 MB/s | Taxa de entrada antes da perturbação |
| Remoção nominal | 100 MB/s | Taxa efetiva inicial de remoção |
| Constante de tempo | 2 s | Dinâmica da taxa efetiva de remoção |
| Limites de remoção solicitada | 0 a 300 MB/s | Saturação do comando $e_c(t)$ |
| Instante da perturbação | 60 s | Início do aumento da entrada |
| Variação da entrada | +40 MB/s | Entrada passa de 100 para 140 MB/s |
| Duração da simulação | 120 s | Horizonte padrão de simulação |
| Passo de simulação | 0,05 s | Intervalo de cálculo padrão |

A perturbação representa um aumento persistente da demanda de armazenamento: a partir de $t=60\,s$, a taxa de entrada passa de 100 para 140 MB/s e permanece nesse valor até o final da simulação.

## Controladores

O simulador implementa quatro estruturas de controle:

- **P:** ação proporcional ao erro entre a referência e a redução medida da ocupação.
- **PI:** combina as ações proporcional e integral, permitindo corrigir o erro em regime permanente.
- **PD:** combina as ações proporcional e derivativa. A derivada é filtrada por um filtro de primeira ordem.
- **PID:** reúne as ações proporcional, integral e derivativa filtrada.

Os ganhos iniciais configurados no código são valores de partida para comparação, não uma afirmação de sintonia ótima:

<div align="center">

| Controlador | $K_P$ | $K_I$ | $K_D$ | $N$ |
|:---:|:---:|:---:|:---:|:---:|
| P   | 0,80 | 0 | 0 | 10 |
| PI  | 0,20 | 0,02 | 0 | 10 |
| PD  | 0,50 | 0 | 0,50 | 10 |
| PID | 0,40 | 0,04 | 0,08 | 10 |

</div>

A implementação considera saturação da taxa solicitada e utiliza uma estratégia anti-windup por _clamping_ nos controladores com ação integral. A ocupação também é limitada aos valores físicos entre 0 e 8.192 MB.

## Instalação

É necessário ter Python instalado. Recomenda-se utilizar um ambiente virtual para manter as dependências do projeto isoladas.

### Linux

Na raiz do projeto, execute:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib
# ou pip install -r req.txt
```

Em distribuições Linux nas quais o Tkinter não esteja disponível na instalação do Python, instale também o pacote do sistema correspondente. No Ubuntu/Debian, por exemplo:

```bash
sudo apt install python3-tk
```

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib
```

As dependências Python utilizadas diretamente pelo projeto são **NumPy**, **SciPy** e **Matplotlib**. A interface gráfica utiliza **Tkinter**, que normalmente acompanha as distribuições do Python com suporte a Tcl/Tk.

## Execução

Execute os comandos a seguir a partir da **raiz do projeto**, onde estão as pastas `src/` e `data/`.

### Iniciar a interface gráfica

```bash
python src/interface.py
```

A interface apresenta a simulação animada e permite:

- selecionar o controlador P, PI, PD ou PID;
- pausar, continuar e reiniciar a simulação;
- editar os ganhos $K_P$, $K_I$, $K_D$ e o filtro derivativo $N$;
- editar a ocupação inicial, a referência de redução, a entrada nominal, a intensidade e o instante da perturbação, o limite máximo de remoção e o tempo total;
- aplicar os valores informados ou restaurar os parâmetros padrão;
- acompanhar as variáveis do sistema, a equação do controlador, os gráficos e o registro de eventos no terminal integrado.

A área de animação representa a entrada de dados, a memória cache, a saída/remoção e o sinal enviado pelo controlador. Quando a perturbação começa, o fluxo de entrada muda de aparência e a interface indica que a perturbação está ativa.

Os gráficos da interface acompanham a ocupação do cache e as taxas de remoção solicitada e efetiva. Também são indicados a referência, a capacidade máxima, o instante da perturbação e os limites de saturação.

### Executar a análise numérica

```bash
python src/main.py
```

Esse modo executa a análise proporcional, calcula polos e margens de estabilidade, simula os controladores P, PI, PD e PID com os ganhos padrão, calcula as métricas de desempenho, imprime uma comparação no terminal e gera os arquivos de resultados na pasta `data/`.

> **Importante:** execute o comando a partir da raiz do projeto. Os caminhos de saída são relativos ao diretório atual; executar o script de dentro de `src/` fará com que a pasta `data/` seja criada nesse diretório.

## Resultados gerados

Ao executar `python src/main.py`, são gerados os seguintes arquivos:

| Arquivo | Conteúdo |
|---|---|
| `data/simulacao_cache_comparacao.png` | Respostas temporais comparativas: redução da ocupação, ocupação do cache e taxas de remoção |
| `data/lgr_controladores.png` | Lugar Geométrico das Raízes dos sistemas compensados P, PI, PD e PID |
| `data/bode_p.png` | Diagrama de Bode do sistema em malha aberta com controlador P |
| `data/bode_pi.png` | Diagrama de Bode do sistema em malha aberta com controlador PI |
| `data/bode_pd.png` | Diagrama de Bode do sistema em malha aberta com controlador PD |
| `data/bode_pid.png` | Diagrama de Bode do sistema em malha aberta com controlador PID |
| `data/comparacao_controladores.csv` | Tabela comparativa de ganhos, estabilidade, métricas, margens e taxas de remoção |
| `data/sensibilidade_ruido_medicao.png` | Ensaio ilustrativo da sensibilidade do PID ao ruído de medição |

O CSV utiliza ponto e vírgula como separador e é gravado com codificação UTF-8 com BOM, facilitando sua abertura em planilhas eletrônicas.

## Métricas avaliadas

O programa calcula e apresenta indicadores para comparar o comportamento dos controladores:

- **Tempo de subida:** intervalo entre os cruzamentos de 10% e 90% da referência de redução.
- **Tempo de acomodação:** instante em que a resposta permanece na faixa de ±2% da referência.
- **Sobressinal máximo:** maior ultrapassagem da referência, em porcentagem.
- **Erro antes da perturbação:** erro absoluto médio nos últimos cinco segundos anteriores ao início da perturbação.
- **Erro final:** erro absoluto médio nos últimos cinco segundos da simulação.
- **Tempo de recuperação:** tempo, contado a partir da perturbação, até a resposta retornar e permanecer na faixa de ±2% da referência.
- **Margens de ganho e de fase:** estimadas a partir da resposta em frequência da malha aberta.
- **Taxas de remoção:** valores mínimos e máximos solicitados e efetivos, além da fração da simulação em saturação.
- **Estabilidade linear:** avaliada pelos polos de malha fechada.

Na interface, os requisitos de tempo de subida (até 25 s), tempo de acomodação (até 50 s), sobressinal (até 10%) e erro antes da perturbação (até 40 MB) são apresentados com indicação de aprovação ou reprovação. Esses limites são critérios de avaliação exibidos pelo programa; devem ser interpretados em conjunto com as respostas e demais métricas.

## Organização do código

### `src/main.py`

Contém a implementação matemática e numérica do projeto:

- parâmetros do sistema e ganhos padrão;
- construção das funções de transferência dos controladores;
- cálculo de polos, margens de ganho e de fase e análise proporcional;
- simulação discreta do sistema com perturbação, saturação, limites físicos e anti-windup;
- cálculo das métricas de desempenho;
- geração dos gráficos, da tabela CSV e do ensaio de sensibilidade a ruído.

O módulo também pode ser importado por `interface.py` sem iniciar automaticamente a análise completa.

### `src/interface.py`

Contém a interface gráfica construída com Tkinter e Matplotlib. Ela importa as funções de simulação e cálculo de métricas de `main.py`; assim, o modelo do sistema não é implementado novamente na interface.

## Observações

- Os ganhos padrão são parâmetros iniciais para os ensaios e podem ser alterados na interface ou no código para novas comparações.
- O ruído de medição está desativado no cenário padrão. O gráfico de sensibilidade é um ensaio separado, gerado com níveis de ruído de 0, 1, 3 e 5 MB.
- A simulação considera taxas médias de entrada e remoção. Não modela individualmente objetos, fragmentação, atrasos de comunicação ou políticas específicas de substituição do cache.
- A análise linear por função de transferência e polos deve ser diferenciada da simulação temporal, que considera saturação e limites físicos.
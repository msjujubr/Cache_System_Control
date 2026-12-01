import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    from main import (
        Q_MAX,
        DT,
        EC_MIN,
        EC_MAX,
        GANHOS_PADRAO,
        PARAMS_PADRAO,
        simulate_controller,
        compute_metrics,
    )
except ImportError as exc:
    raise ImportError(
        "Nao foi possivel importar main.py. Mantenha main.py e interface.py "
        "no mesmo diretorio e verifique as dependencias."
    ) from exc


# Apresentacao da equacao do controlador
def _termo_com_sinal(valor: float, expressao: str) -> str:
    sinal = "+" if valor >= 0.0 else "-"
    return rf" {sinal} {abs(valor):.4f}{expressao}"


def formatar_equacao_latex(ctrl_type: str, gains: dict) -> str:
    nome = ctrl_type.upper()
    kp = float(gains["kp"])
    ki = float(gains["ki"])
    kd = float(gains["kd"])
    n = float(gains["n"])

    if nome == "P":
        return rf"$C(s) = K_P = {kp:.4f}$"
    if nome == "PI":
        return (
            rf"$C(s) = K_P + \frac{{K_I}}{{s}} = {kp:.4f}"
            + _termo_com_sinal(ki, rf"\frac{{1}}{{s}}")
            + "$"
        )
    if nome == "PD":
        return (
            rf"$C(s) = K_P + \frac{{K_D N s}}{{s+N}} = {kp:.4f}"
            + _termo_com_sinal(kd, rf"\frac{{{n:.1f}s}}{{s+{n:.1f}}}")
            + "$"
        )
    if nome == "PID":
        return (
            rf"$C(s) = K_P + \frac{{K_I}}{{s}} + \frac{{K_D N s}}{{s+N}}"
            + rf" = {kp:.4f}"
            + _termo_com_sinal(ki, r"\frac{1}{s}")
            + _termo_com_sinal(kd, rf"\frac{{{n:.1f}s}}{{s+{n:.1f}}}")
            + "$"
        )
    raise ValueError("Controlador deve ser P, PI, PD ou PID.")


# Interface grafica
class CacheSimuladorGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Simulador Grafico Interativo — Sistema de Cache")
        self.root.geometry("1460x940")
        self.root.minsize(1180, 780)
        self.root.configure(bg="#f3f4f6")

        self.ctrl_var = tk.StringVar(value="PID")
        self.running = True
        self.idx = 0
        self.timer_id = None
        self._pert_log_emitida = False
        self._ultimo_indice_logado = -1
        self.frame_interval_ms = max(10, int(round(DT * 1000.0)))

        self.gains_atuais = {nome: dict(valores) for nome, valores in GANHOS_PADRAO.items()}
        self.params_atuais = dict(PARAMS_PADRAO)
        self.sim_atual = None
        self.metrics_atual = None

        self._construir_layout()
        self._preencher_campos_parametros()
        self._carregar_controlador("PID")

        self.root.protocol("WM_DELETE_WINDOW", self._fechar)
        self.timer_id = self.root.after(0, self._agendar_tick)

    # layout
    def _construir_layout(self):
        top_bar = tk.Frame(self.root, bg="#1f2937", padx=12, pady=7)
        top_bar.pack(fill=tk.X)

        tk.Label(
            top_bar,
            text="TEMA 6 — SISTEMA DE CACHE (RAM 8.192 MB)",
            bg="#1f2937", fg="#f9fafb",
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 18))

        tk.Label(
            top_bar, text="Controlador:", bg="#1f2937", fg="#d1d5db",
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT)

        combo = ttk.Combobox(
            top_bar,
            textvariable=self.ctrl_var,
            values=["P", "PI", "PD", "PID"],
            state="readonly",
            width=7,
            font=("Segoe UI", 10, "bold"),
        )
        combo.pack(side=tk.LEFT, padx=6)
        combo.bind(
            "<<ComboboxSelected>>",
            lambda _event: self._carregar_controlador(self.ctrl_var.get()),
        )

        self.btn_play = tk.Button(
            top_bar, text="Pausar", command=self._alternar_play,
            bg="#2563eb", fg="white", relief=tk.FLAT,
            padx=12, pady=3, font=("Segoe UI", 9, "bold"),
        )
        self.btn_play.pack(side=tk.LEFT, padx=6)

        tk.Button(
            top_bar, text="Reiniciar", command=self._reiniciar,
            bg="#4b5563", fg="white", relief=tk.FLAT,
            padx=12, pady=3, font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=2)

        upper_pane = tk.Frame(self.root, bg="#f3f4f6", padx=8, pady=6)
        upper_pane.pack(fill=tk.BOTH, expand=True)

        left_col = tk.Frame(upper_pane, bg="#f3f4f6", width=600)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 8))
        left_col.pack_propagate(False)

        right_col = tk.Frame(upper_pane, bg="#ffffff", relief=tk.RIDGE, bd=1)
        right_col.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Variaveis de interesse.
        vars_box = tk.LabelFrame(
            left_col, text="Variaveis de Interesse (Tempo Real)",
            bg="#e0f2fe", fg="#0f172a",
            font=("Segoe UI", 9, "bold"), padx=8, pady=4,
        )
        vars_box.pack(fill=tk.X, pady=(0, 5))
        self.lbl_vars = tk.Label(
            vars_box, text="", justify=tk.LEFT, anchor="w",
            bg="#e0f2fe", fg="#0f172a",
            font=("Consolas", 8, "bold"),
        )
        self.lbl_vars.pack(fill=tk.X)

        # Animacao do fluxo e dos blocos de memoria.
        anim_box = tk.LabelFrame(
            left_col, text="Fluxo de Dados e Ocupacao da Memoria Cache",
            bg="#ffffff", fg="#111827",
            font=("Segoe UI", 9, "bold"), padx=6, pady=3,
        )
        anim_box.pack(fill=tk.X, pady=(0, 5))
        self.canvas = tk.Canvas(
            anim_box, width=550, height=225, bg="#f8fafc",
            highlightthickness=1, highlightbackground="#cbd5e1",
        )
        self.canvas.pack(anchor="center")

        # Equacao do controlador.
        eq_box = tk.LabelFrame(
            left_col, text="Funcao de Transferencia do Controlador",
            bg="#ffffff", fg="#111827",
            font=("Segoe UI", 9, "bold"), padx=6, pady=2,
        )
        eq_box.pack(fill=tk.X, pady=(0, 5))
        self.fig_eq = Figure(figsize=(5.7, 0.72), dpi=100)
        self.fig_eq.patch.set_facecolor("#ffffff")
        self.ax_eq = self.fig_eq.add_axes([0.01, 0.02, 0.98, 0.96])
        self.ax_eq.axis("off")
        self.txt_eq = self.ax_eq.text(
            0.5, 0.5, "", fontsize=9, ha="center", va="center",
            color="#111827",
        )
        self.canvas_eq = FigureCanvasTkAgg(self.fig_eq, master=eq_box)
        self.canvas_eq.get_tk_widget().pack(fill=tk.X)

        # Edicao de ganhos e parametros do cenario.
        edit_box = tk.LabelFrame(
            left_col, text="Parametros do Controlador e do Sistema",
            bg="#fffbeb", fg="#111827",
            font=("Segoe UI", 9, "bold"), padx=8, pady=5,
        )
        edit_box.pack(fill=tk.X, pady=(0, 5))

        self.entries = {}
        campos = [
            ("kp", "Kp:", 0, 0),
            ("ki", "Ki:", 0, 2),
            ("kd", "Kd:", 0, 4),
            ("n", "Filtro N:", 0, 6),
            ("q_init", "q0 [MB]:", 1, 0),
            ("xr", "Ref. x [MB]:", 1, 2),
            ("a_nom", "a_nom [MB/s]:", 1, 4),
            ("da_pert", "Δa [MB/s]:", 1, 6),
            ("t_pert", "t_pert [s]:", 2, 0),
            ("ec_max", "e_c max.:", 2, 2),
            ("t_end", "Tempo [s]:", 2, 4),
        ]
        for chave, rotulo, linha, coluna in campos:
            tk.Label(
                edit_box, text=rotulo, bg="#fffbeb", fg="#1f2937",
                font=("Consolas", 8, "bold"),
            ).grid(row=linha, column=coluna, sticky="e", padx=(2, 2), pady=2)
            entrada = tk.Entry(edit_box, width=8, font=("Consolas", 8))
            entrada.grid(row=linha, column=coluna + 1, sticky="w", padx=(0, 6), pady=2)
            self.entries[chave] = entrada

        btn_frame = tk.Frame(edit_box, bg="#fffbeb")
        btn_frame.grid(row=2, column=6, columnspan=2, sticky="e", padx=2)
        tk.Button(
            btn_frame, text="Aplicar", command=self._aplicar_valores,
            bg="#059669", fg="white", relief=tk.FLAT,
            padx=8, pady=1, font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(
            btn_frame, text="Padrao", command=self._restaurar_padrao,
            bg="#6b7280", fg="white", relief=tk.FLAT,
            padx=8, pady=1, font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        # Indicadores de desempenho.
        req_box = tk.LabelFrame(
            left_col, text="Requisitos de Desempenho e Perturbacao",
            bg="#ffffff", fg="#111827",
            font=("Segoe UI", 9, "bold"), padx=8, pady=4,
        )
        req_box.pack(fill=tk.BOTH, expand=True)
        self.lbl_req = tk.Label(
            req_box, text="", justify=tk.LEFT, anchor="nw",
            bg="#ffffff", fg="#111827",
            font=("Consolas", 8),
        )
        self.lbl_req.pack(fill=tk.BOTH, expand=True)

        # Graficos: ocupacao e variavel manipulada.
        self.fig = Figure(figsize=(7.5, 6.4), dpi=100)
        self.fig.patch.set_facecolor("#ffffff")
        self.ax_ctrl, self.ax_man = self.fig.subplots(2, 1, sharex=True)
        self.fig.subplots_adjust(
            left=0.13, right=0.97, top=0.93, bottom=0.10, hspace=0.28
        )
        self.canvas_fig = FigureCanvasTkAgg(self.fig, master=right_col)
        self.canvas_fig.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        tk.Frame(self.root, bg="#1f2937", height=4).pack(
            side=tk.BOTTOM, fill=tk.X
        )

        scrollbar.config(command=self.txt_term.yview)
        
    def _preencher_campos_parametros(self):
        ctrl = self.ctrl_var.get()
        ganhos = self.gains_atuais[ctrl]
        params = self.params_atuais
        valores = {
            "kp": f"{ganhos['kp']:.4f}",
            "ki": f"{ganhos['ki']:.4f}",
            "kd": f"{ganhos['kd']:.4f}",
            "n": f"{ganhos['n']:.1f}",
            "q_init": f"{params['q_init']:.1f}",
            "xr": f"{params['xr']:.1f}",
            "a_nom": f"{params['a_nom']:.1f}",
            "da_pert": f"{params['da_pert']:.1f}",
            "t_pert": f"{params['t_pert']:.1f}",
            "ec_max": f"{params['ec_max']:.1f}",
            "t_end": f"{params['t_end']:.1f}",
        }
        for chave, valor in valores.items():
            entrada = self.entries[chave]
            entrada.delete(0, tk.END)
            entrada.insert(0, valor)

    @staticmethod
    def _ler_float(entrada: tk.Entry, nome: str) -> float:
        texto = entrada.get().strip().replace(",", ".")
        try:
            return float(texto)
        except ValueError as exc:
            raise ValueError(f"O campo '{nome}' deve conter um número valido.") from exc

    def _aplicar_valores(self):
        ctrl = self.ctrl_var.get()
        try:
            ganhos = {
                "kp": self._ler_float(self.entries["kp"], "Kp"),
                "ki": self._ler_float(self.entries["ki"], "Ki"),
                "kd": self._ler_float(self.entries["kd"], "Kd"),
                "n": self._ler_float(self.entries["n"], "Filtro N"),
            }
            novos_params = dict(self.params_atuais)
            novos_params.update({
                "q_init": self._ler_float(self.entries["q_init"], "q0"),
                "xr": self._ler_float(self.entries["xr"], "Referencia"),
                "a_nom": self._ler_float(self.entries["a_nom"], "a_nom"),
                "da_pert": self._ler_float(self.entries["da_pert"], "Delta a"),
                "t_pert": self._ler_float(self.entries["t_pert"], "t_pert"),
                "ec_max": self._ler_float(self.entries["ec_max"], "e_c maximo"),
                "t_end": self._ler_float(self.entries["t_end"], "Tempo total"),
            })

            # Mantem o equilibrio nominal entre entrada e remocao.
            novos_params["e_nom"] = novos_params["a_nom"]

            # Valida os dados executando a rotina central antes de alterar o
            # estado da interface. Nao ha uma segunda implementacao do modelo.
            simulate_controller(ctrl, ganhos, novos_params)

            self.gains_atuais[ctrl] = ganhos
            self.params_atuais = novos_params
            self._log_terminal(
                f"[CONFIG] {ctrl}: Kp={ganhos['kp']:.4f}, Ki={ganhos['ki']:.4f}, "
                f"Kd={ganhos['kd']:.4f}, N={ganhos['n']:.2f}; "
                f"q0={novos_params['q_init']:.1f} MB, xr={novos_params['xr']:.1f} MB, "
                f"t_pert={novos_params['t_pert']:.1f} s, "
                f"Δa={novos_params['da_pert']:.1f} MB/s."
            )
            self._carregar_controlador(ctrl)
        except (ValueError, KeyError) as err:
            messagebox.showerror(
                "Valor invalido",
                f"Nao foi possivel aplicar os valores:\n{err}",
            )

    def _restaurar_padrao(self):
        ctrl = self.ctrl_var.get()
        self.gains_atuais = {nome: dict(valores) for nome, valores in GANHOS_PADRAO.items()}
        self.params_atuais = dict(PARAMS_PADRAO)
        self._preencher_campos_parametros()
        self._log_terminal(f"[CONFIG] Parametros padrao restaurados ({ctrl}).")
        self._carregar_controlador(ctrl)

    def _limpar_terminal(self):
        """Compatibilidade com chamadas antigas; o painel foi removido."""
        return None

    def _log_terminal(self, linha: str):
        """Mantido para compatibilidade; os logs não são exibidos."""
        return None

    @staticmethod
    def _formatar_numero(valor, casas=2, unidade=""):
        if valor is None or not np.isfinite(valor):
            texto = "N/A"
        else:
            texto = f"{valor:.{casas}f}"
        return f"{texto}{unidade}"

    @staticmethod
    def _tag(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    def _carregar_controlador(self, ctrl_type: str):
        ctrl_type = ctrl_type.upper()
        self.ctrl_type = ctrl_type
        self.ctrl_var.set(ctrl_type)
        self.idx = 0
        self._pert_log_emitida = False
        self._ultimo_indice_logado = -1

        ganhos = self.gains_atuais[ctrl_type]
        self._preencher_campos_parametros()
        self.txt_eq.set_text(formatar_equacao_latex(ctrl_type, ganhos))
        self.txt_eq.set_fontsize(8 if ctrl_type in ("PD", "PID") else 9)
        self.canvas_eq.draw_idle()

        try:
            self.sim_atual = simulate_controller(ctrl_type, ganhos, self.params_atuais)
            self.metrics_atual = compute_metrics(self.sim_atual, ctrl_type)
        except (ValueError, KeyError) as err:
            messagebox.showerror("Erro na simulacao", str(err))
            return

        self._atualizar_painel_requisitos()
        self._configurar_graficos()
        self._log_terminal(f"--- Controlador {ctrl_type} carregado (t = 0,0 s) ---")
        self._atualizar_quadro(registrar_log=True)

    def _atualizar_painel_requisitos(self):
        m = self.metrics_atual
        ok_tr = np.isfinite(m["tr"]) and m["tr"] <= 25.0
        ok_ts = np.isfinite(m["ts"]) and m["ts"] <= 50.0
        ok_os = np.isfinite(m["os"]) and m["os"] <= 10.0
        ok_ess = np.isfinite(m["ess_pre"]) and m["ess_pre"] <= 40.0

        tr = self._formatar_numero(m["tr"], 2, " s")
        ts = self._formatar_numero(m["ts"], 2, " s")
        os_pct = self._formatar_numero(m["os"], 2, " %")
        erro_pre = self._formatar_numero(m["ess_pre"], 2, " MB")
        erro_final = self._formatar_numero(m["ess_end"], 2, " MB")
        recuperacao = (
            f"{m['t_rec']:.2f} s" if np.isfinite(m["t_rec"]) else "nao recuperou ate o fim"
        )
        margem_fase = self._formatar_numero(m.get("pm", np.nan), 2, "°")
        margem_ganho = self._formatar_numero(m.get("gm", np.nan), 2, " dB")

        texto = (
            f"Tempo de subida (≤ 25 s)          : {tr:>12s} [{self._tag(ok_tr)}]\n"
            f"Tempo de acomodacao (≤ 50 s)      : {ts:>12s} [{self._tag(ok_ts)}]\n"
            f"Sobressinal maximo (≤ 10%)        : {os_pct:>12s} [{self._tag(ok_os)}]\n"
            f"Erro pre-perturbacao (≤ 40 MB)    : {erro_pre:>12s} [{self._tag(ok_ess)}]\n"
            f"Erro final (últimos 5 s)          : {erro_final:>12s}\n"
            f"Tempo de recuperacao (faixa ±2%)  : {recuperacao}\n"
            f"Margem de fase / ganho            : {margem_fase} / {margem_ganho}\n"
            f"Remocao solicitada max.           : {m['ec_max']:.2f} MB/s\n"
            f"Remocao efetiva max.              : {m['e_max']:.2f} MB/s\n"
            f"Estabilidade linear               : {'ESTaVEL' if m.get('stable') else 'INSTaVEL'}"
        )
        self.lbl_req.configure(text=texto)

    def _configurar_graficos(self):
        sim = self.sim_atual
        t = sim["t"]
        q_des = sim["q_desired"]
        t_pert = sim["t_pert"]
        ec_min = sim["ec_min"]
        ec_max = sim["ec_max"]

        self.ax_ctrl.clear()
        self.ax_ctrl.plot(
            t, sim["q"], color="#1d4ed8", linewidth=2.0,
            label="Ocupacao q(t) [MB]",
        )
        self.ax_ctrl.axhline(
            q_des, color="#16a34a", linestyle="--", linewidth=1.2,
            label=f"Referencia ({q_des:.0f} MB)",
        )
        self.ax_ctrl.axhline(
            Q_MAX, color="#dc2626", linestyle=":", linewidth=1.1,
            label=f"Capacidade ({Q_MAX:.0f} MB)",
        )
        self.ax_ctrl.axvline(
            t_pert, color="#d97706", linestyle="-.", linewidth=1.1,
            label=f"Perturbacao (t={t_pert:.0f} s)",
        )
        self.pt_ctrl, = self.ax_ctrl.plot(
            [t[0]], [sim["q"][0]], "o", color="#dc2626", markersize=6,
        )
        self.ax_ctrl.set_ylabel("Ocupacao q(t) [MB]")
        self.ax_ctrl.set_ylim(0.0, Q_MAX * 1.05)
        self.ax_ctrl.set_title(f"Variavel controlada — Controlador {self.ctrl_type}")
        self.ax_ctrl.grid(True, alpha=0.3)
        self.ax_ctrl.legend(loc="upper right", fontsize=8, ncol=2)

        self.ax_man.clear()
        self.ax_man.plot(
            t, sim["ec"], color="#0f766e", linewidth=2.0,
            label="Solicitada e_c(t) [MB/s]",
        )
        self.ax_man.plot(
            t, sim["e"], color="#9333ea", linestyle="--", linewidth=1.5,
            label="Efetiva e(t) [MB/s]",
        )
        self.ax_man.axhline(
            ec_max, color="#dc2626", linestyle="--", linewidth=1.1,
            label=f"Saturacao max. ({ec_max:.0f} MB/s)",
        )
        self.ax_man.axhline(
            ec_min, color="#dc2626", linestyle=":", linewidth=1.1,
            label=f"Saturacao min. ({ec_min:.0f} MB/s)",
        )
        self.ax_man.axvline(t_pert, color="#d97706", linestyle="-.", linewidth=1.1)
        self.pt_man, = self.ax_man.plot(
            [t[0]], [sim["ec"][0]], "o", color="#dc2626", markersize=6,
        )
        self.ax_man.set_xlabel("Tempo t [s]")
        self.ax_man.set_ylabel("Taxa de remocao [MB/s]")
        limite_inferior = min(-10.0, ec_min - 10.0)
        limite_superior = max(ec_max + 30.0, float(np.max(sim["e"])) + 10.0)
        self.ax_man.set_ylim(limite_inferior, limite_superior)
        self.ax_man.grid(True, alpha=0.3)
        self.ax_man.legend(loc="upper right", fontsize=8, ncol=2)
        self.canvas_fig.draw_idle()

    def _atualizar_quadro(self, registrar_log: bool = False):
        if self.sim_atual is None:
            return

        sim = self.sim_atual
        k = min(self.idx, len(sim["t"]) - 1)
        t_atual = float(sim["t"][k])
        qk = float(sim["q"][k])
        xk = float(sim["x"][k])
        ak = float(sim["a"][k])
        eck = float(sim["ec"][k])
        ek = float(sim["e"][k])
        xr = float(sim["xr"])
        q_des = float(sim["q_desired"])
        t_pert = float(sim["t_pert"])
        ec_min = float(sim["ec_min"])
        ec_max = float(sim["ec_max"])

        pert_ativa = t_atual >= t_pert
        saturado = (eck <= ec_min + 1e-6) or (eck >= ec_max - 1e-6)
        livre = max(0.0, Q_MAX - qk)
        frac_q = float(np.clip(qk / Q_MAX, 0.0, 1.0))

        texto_variaveis = (
            f"t = {t_atual:6.2f} s | Ocupacao: {qk:7.1f} MB ({100.0*frac_q:5.1f}%) | "
            f"Livre: {livre:7.1f} MB\n"
            f"Reducao x(t): {xk:7.1f} MB | Referencia: {xr:7.1f} MB | "
            f"Entrada a(t): {ak:6.1f} MB/s\n"
            f"Remocao efetiva e(t): {ek:6.1f} MB/s | Solicitada e_c(t): {eck:6.1f} MB/s | "
            f"{'PERTURBACAO ATIVA' if pert_ativa else 'REGIME NOMINAL'}"
        )
        self.lbl_vars.configure(text=texto_variaveis)

        self._desenhar_sistema(
            t_atual=t_atual,
            qk=qk,
            ak=ak,
            ek=ek,
            eck=eck,
            frac_q=frac_q,
            livre=livre,
            pert_ativa=pert_ativa,
            saturado=saturado,
            ec_min=ec_min,
            ec_max=ec_max,
        )

        self.pt_ctrl.set_data([t_atual], [qk])
        self.pt_man.set_data([t_atual], [eck])
        self.canvas_fig.draw_idle()

    def _desenhar_sistema(
        self,
        t_atual: float,
        qk: float,
        ak: float,
        ek: float,
        eck: float,
        frac_q: float,
        livre: float,
        pert_ativa: bool,
        saturado: bool,
        ec_min: float,
        ec_max: float,
    ):
        
        c = self.canvas
        c.delete("all")
        c.create_text(
            275, 12, text="FLUXO DE DADOS E CONTROLE DA OCUPACAO",
            fill="#0f172a", font=("Segoe UI", 9, "bold"),
        )

        sim = self.sim_atual or {}
        a_nom = float(sim.get("a_nom", ak))
        da_pert = float(sim.get("da_pert", 0.0))
        t_pert = float(sim.get("t_pert", 60.0))
        fluxo_aumentado = pert_ativa and ak > a_nom + 1e-9

        # Entrada de dados.
        c.create_rectangle(12, 39, 132, 103, fill="#dbeafe", outline="#2563eb", width=2)
        c.create_text(72, 52, text="ENTRADA", fill="#1e3a8a", font=("Segoe UI", 8, "bold"))
        c.create_text(72, 72, text=f"a(t) = {ak:.1f}", fill="#1d4ed8", font=("Segoe UI", 10, "bold"))
        c.create_text(72, 89, text="MB/s", fill="#1e40af", font=("Segoe UI", 8))

        # Fluxo animado: mais particulas e maior frequencia apos a perturbacao.
        cor_fluxo = "#ea580c" if fluxo_aumentado else "#2563eb"
        c.create_line(135, 70, 166, 70, arrow=tk.LAST, fill=cor_fluxo, width=3)
        quantidade = 5 if fluxo_aumentado else 2
        frequencia = 2.8 if fluxo_aumentado else 1.1
        fase_tempo = (t_atual * frequencia) % 1.0
        for i in range(quantidade):
            fase = (fase_tempo + i / quantidade) % 1.0
            px = 136.0 + fase * 27.0
            raio = 3.2 if fluxo_aumentado else 2.6
            c.create_oval(
                px - raio, 70 - raio, px + raio, 70 + raio,
                fill=cor_fluxo, outline="#ffffff", width=0.5,
            )
        if fluxo_aumentado:
            aumento_pct = ((ak / a_nom) - 1.0) * 100.0 if a_nom > 0 else 0.0
            c.create_text(
                151, 49, text=f"+{aumento_pct:.0f}%",
                fill="#c2410c", font=("Segoe UI", 7, "bold"),
            )

        # Cache: as celulas representam a fracao atualmente ocupada.
        mx0, my0, mx1, my1 = 171, 35, 379, 111
        c.create_rectangle(mx0, my0, mx1, my1, fill="#f8fafc", outline="#334155", width=2)
        c.create_text(
            (mx0 + mx1) / 2, 26, text="MEMoRIA CACHE",
            fill="#0f172a", font=("Segoe UI", 8, "bold"),
        )
        cols, rows = 8, 3
        gap, bw, bh = 4, 21, 15
        preenchidos = int(round(frac_q * cols * rows))
        for i in range(cols * rows):
            linha, coluna = divmod(i, cols)
            x0 = mx0 + 7 + coluna * (bw + gap)
            y0 = my0 + 7 + linha * (bh + 4)
            if i < preenchidos:
                if frac_q >= 0.85:
                    preenchimento = "#ef4444"
                elif frac_q >= 0.65:
                    preenchimento = "#f59e0b"
                else:
                    preenchimento = "#3b82f6"
            else:
                preenchimento = "#e2e8f0"
            c.create_rectangle(
                x0, y0, x0 + bw, y0 + bh,
                fill=preenchimento, outline="#94a3b8", width=1,
            )
        c.create_text(
            275, 121, text=f"{qk:.0f} / {Q_MAX:.0f} MB  |  {100.0*frac_q:.1f}% ocupado",
            fill="#0f172a", font=("Segoe UI", 8, "bold"),
        )
        c.create_text(
            275, 135, text=f"Espaco livre: {livre:.0f} MB",
            fill="#475569", font=("Segoe UI", 8),
        )

        # Saida/remocao: representa a taxa efetiva que deixa o cache.
        c.create_line(384, 70, 414, 70, arrow=tk.LAST, fill="#059669", width=3)
        c.create_rectangle(418, 39, 538, 103, fill="#dcfce7", outline="#059669", width=2)
        c.create_text(
            478, 52, text="SAiDA / REMOcaO", fill="#065f46",
            font=("Segoe UI", 8, "bold"),
        )
        c.create_text(
            478, 72, text=f"e(t) = {ek:.1f}", fill="#047857",
            font=("Segoe UI", 10, "bold"),
        )
        c.create_text(478, 89, text="MB/s", fill="#065f46", font=("Segoe UI", 8))

        # Comando do controlador ligado diretamente à saida, sem bloco intermediário.
        c.create_rectangle(26, 163, 222, 207, fill="#ede9fe", outline="#7c3aed", width=2)
        c.create_text(
            124, 174, text=f"CONTROLADOR {self.ctrl_type}",
            fill="#5b21b6", font=("Segoe UI", 8, "bold"),
        )
        c.create_text(
            124, 192, text=f"Comando e_c(t) = {eck:.1f} MB/s",
            fill="#4c1d95", font=("Segoe UI", 8, "bold"),
        )
        c.create_line(
            225, 185, 478, 185, 478, 107,
            arrow=tk.LAST, fill="#7c3aed", width=2,
        )
        c.create_text(
            350, 172, text=f"Limites de e_c: {ec_min:.0f} a {ec_max:.0f} MB/s",
            fill="#6d28d9", font=("Segoe UI", 8),
        )
        c.create_text(
            350, 201, text="Dinâmica de remocao: τ_e = 2 s",
            fill="#6d28d9", font=("Segoe UI", 8),
        )
        if saturado:
            c.create_text(
                350, 151, text="SATURADO",
                fill="#dc2626", font=("Segoe UI", 8, "bold"),
            )

        # Indicacao discreta do instante e da intensidade da perturbacao.
        if fluxo_aumentado:
            legenda_pert = (
                f"PERTURBAcaO ATIVA: {a_nom:.0f} → {ak:.0f} MB/s "
                f"(Δa = {da_pert:+.0f} MB/s)"
            )
            cor_legenda = "#dc2626"
        else:
            legenda_pert = f"Entrada nominal: {a_nom:.0f} MB/s | Perturbacao em t = {t_pert:.0f} s"
            cor_legenda = "#64748b"
        c.create_text(
            275, 218, text=legenda_pert,
            fill=cor_legenda, font=("Segoe UI", 8, "bold"),
        )

    def _agendar_tick(self):
        if self.running and self.sim_atual is not None:
            deve_logar = (self.idx % 10 == 0) or (self.idx == len(self.sim_atual["t"]) - 1)
            self._atualizar_quadro(registrar_log=deve_logar)

            if self.idx < len(self.sim_atual["t"]) - 1:
                self.idx += 1
            else:
                self.idx = 0
                self._pert_log_emitida = False
                self._ultimo_indice_logado = -1
                self._log_terminal(
                    f"--- Ciclo concluido ({self.params_atuais['t_end']:.1f} s). Reiniciando ---"
                )

        self.timer_id = self.root.after(self.frame_interval_ms, self._agendar_tick)

    def _alternar_play(self):
        self.running = not self.running
        self.btn_play.configure(text="Pausar" if self.running else "Continuar")
        self._log_terminal(
            f"[ESTADO] Simulacao {'retomada' if self.running else 'pausada'}."
        )

    def _reiniciar(self):
        self.idx = 0
        self.running = True
        self._pert_log_emitida = False
        self._ultimo_indice_logado = -1
        self.btn_play.configure(text="Pausar")
        self._log_terminal(f"[ESTADO] Simulacao reiniciada ({self.ctrl_type}).")
        self._atualizar_quadro(registrar_log=True)

    def _fechar(self):
        if self.timer_id is not None:
            try:
                self.root.after_cancel(self.timer_id)
            except tk.TclError:
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    CacheSimuladorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
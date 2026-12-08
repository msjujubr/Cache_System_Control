import csv
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

# Modelo incremental:
#     G(s) = X(s) / U(s) = 1 / [s (tau_e s + 1)]

# Convencões:
#     q(t)   : ocupacao do cache [MB]
#     a(t)   : taxa de entrada de dados [MB/s]
#     e(t)   : taxa efetiva de remocao [MB/s]
#     e_c(t) : taxa solicitada de remocao [MB/s]
#     x(t)   : reducao da ocupacao, x = q_init - q [MB]
#     u(t)   : comando incremental, u = e_c - e_nom [MB/s]
  
Q_MAX = 8192.0
Q_INIT = 6000.0
A_NOM = 100.0
E_NOM = 100.0
TAU_E = 2.0

EC_MIN = 0.0
EC_MAX = 300.0
U_MIN = EC_MIN - E_NOM
U_MAX = EC_MAX - E_NOM

XR_TARGET = 2000.0
T_PERT = 60.0
DA_PERT = 40.0
T_END = 120.0
DT = 0.05

# Parametros usados apenas no ensaio opcional de ruido de medicao.
MEASUREMENT_NOISE_STD = 0.0  # MB; zero na simulacao padrao
RANDOM_SEED = 42

NUM_G = np.array([1.0], dtype=float)
DEN_G = np.array([TAU_E, 1.0, 0.0], dtype=float)
num_g = NUM_G.tolist()
den_g = DEN_G.tolist()
G = signal.TransferFunction(NUM_G, DEN_G)

# Ganhos iniciais
Kp_p = 0.8

Kp_pi = 0.20
Ki_pi = 0.02

Kp_pd = 0.50
Kd_pd = 0.50
N_pd = 10.0

Kp_pid = 0.40
Ki_pid = 0.04
Kd_pid = 0.08
N_pid = 10.0


GANHOS_PADRAO = {
    "P": {"kp": Kp_p, "ki": 0.0, "kd": 0.0, "n": 10.0},
    "PI": {"kp": Kp_pi, "ki": Ki_pi, "kd": 0.0, "n": 10.0},
    "PD": {"kp": Kp_pd, "ki": 0.0, "kd": Kd_pd, "n": N_pd},
    "PID": {"kp": Kp_pid, "ki": Ki_pid, "kd": Kd_pid, "n": N_pid},
}

PARAMS_PADRAO = {
    "q_init": Q_INIT,
    "xr": XR_TARGET,
    "a_nom": A_NOM,
    "e_nom": E_NOM,
    "tau_e": TAU_E,
    "t_pert": T_PERT,
    "da_pert": DA_PERT,
    "ec_min": EC_MIN,
    "ec_max": EC_MAX,
    "t_end": T_END,
    "dt": DT,
    "measurement_noise_std": MEASUREMENT_NOISE_STD,
    "random_seed": RANDOM_SEED,
}


# Controladores e analise de malha
def _validar_controlador(ctrl_type: str) -> str:
    nome = str(ctrl_type).upper()
    if nome not in {"P", "PI", "PD", "PID"}:
        raise ValueError("Controlador deve ser P, PI, PD ou PID.")
    return nome

def _ganhos(ctrl_type: str, gains: Optional[dict] = None) -> dict:
    nome = _validar_controlador(ctrl_type)
    resultado = dict(GANHOS_PADRAO[nome])
    if gains:
        resultado.update({k: float(v) for k, v in gains.items() if k in resultado})

    if not all(np.isfinite(resultado[chave]) for chave in ("kp", "ki", "kd", "n")):
        raise ValueError("Todos os ganhos do controlador devem ser números finitos.")

    for chave in ("kp", "ki", "kd", "n"):
        resultado[chave] = float(resultado[chave])
    if nome not in ("PI", "PID"):
        resultado["ki"] = 0.0
    if nome not in ("PD", "PID"):
        resultado["kd"] = 0.0
    if resultado["n"] <= 0.0:
        raise ValueError("O parametro do filtro derivativo N deve ser positivo.")
    return resultado

# Retorna C(s), incluindo o filtro derivativo de primeira ordem.
def build_controller(ctrl_type: str, gains: Optional[dict] = None):
    nome = _validar_controlador(ctrl_type)
    g = _ganhos(nome, gains)
    kp, ki, kd, n = g["kp"], g["ki"], g["kd"], g["n"]

    if nome == "P":
        num, den = [kp], [1.0]
    elif nome == "PI":
        num, den = [kp, ki], [1.0, 0.0]
    elif nome == "PD":
        # C_PD(s) = Kp + Kd*N*s/(s+N)
        num, den = [kp + kd * n, kp * n], [1.0, n]
    else:
        # C_PID(s) = Kp + Ki/s + Kd*N*s/(s+N)
        # Denominador comum: s(s+N).
        num = [kp + kd * n, kp * n + ki, ki * n]
        den = [1.0, n, 0.0]

    return signal.TransferFunction(
        np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    )

# Retorna C(s) e L(s)=C(s)G(s), com realimentacao unitaria
def build_open_loop(ctrl_type: str, gains: Optional[dict] = None, tau_e: float = TAU_E,):
    tau_e = float(tau_e)

    if not np.isfinite(tau_e) or tau_e <= 0.0:
        raise ValueError("tau_e deve ser um numero positivo e finito.")

    controlador = build_controller(ctrl_type, gains)

    # Planta parametrizada com a mesma constante de tempo da simulacao.
    planta = signal.TransferFunction(
        NUM_G,
        np.array([tau_e, 1.0, 0.0], dtype=float),
    )

    malha_aberta = signal.TransferFunction(
        np.polymul(controlador.num, planta.num),
        np.polymul(controlador.den, planta.den),
    )

    return controlador, malha_aberta

# Calcula as raizes da equacao caracteristica 1 + C(s)G(s) = 0
def closed_loop_poles(ctrl_type: str, gains: Optional[dict] = None, tau_e: float = TAU_E,):
    _, malha_aberta = build_open_loop(
        ctrl_type,
        gains,
        tau_e=tau_e,
    )

    denominador_mf = np.polyadd(
        malha_aberta.den,
        malha_aberta.num,
    )

    return np.roots(denominador_mf)
# Estima as margens de ganho e fase por interpolacao logaritmica
def margins_from_ol(malha_aberta, w=None):
    if w is None:
        w = np.logspace(-5, 5, 30000)

    _, magnitude_db, fase_deg = signal.bode(malha_aberta, w=w)
    fase_deg = np.unwrap(np.deg2rad(fase_deg)) * 180.0 / np.pi
    log_w = np.log10(w)

    def cruzamentos(valores, nivel):
        diferenca = valores - nivel
        return np.where(diferenca[:-1] * diferenca[1:] <= 0.0)[0]

    # Margem de ganho: modulo no cruzamento de fase em -180 graus.
    gm_db = np.inf
    idx_fase = cruzamentos(fase_deg, -180.0)
    if len(idx_fase):
        i = int(idx_fase[0])
        delta = fase_deg[i + 1] - fase_deg[i]
        frac = (-180.0 - fase_deg[i]) / delta if delta != 0 else 0.0
        log_wc = log_w[i] + frac * (log_w[i + 1] - log_w[i])
        mag_wc = np.interp(log_wc, log_w, magnitude_db)
        gm_db = -float(mag_wc)

    # Margem de fase: fase no cruzamento de ganho em 0 dB.
    pm_deg = np.inf
    idx_ganho = cruzamentos(magnitude_db, 0.0)
    if len(idx_ganho):
        i = int(idx_ganho[0])
        delta = magnitude_db[i + 1] - magnitude_db[i]
        frac = (0.0 - magnitude_db[i]) / delta if delta != 0 else 0.0
        log_wc = log_w[i] + frac * (log_w[i + 1] - log_w[i])
        fase_wc = np.interp(log_wc, log_w, fase_deg)
        pm_deg = float(180.0 + fase_wc)

    return gm_db, pm_deg, w, magnitude_db, fase_deg


# Simulacao central do sistema
def _validar_parametros(params: dict) -> dict:
    p = dict(PARAMS_PADRAO)
    p.update(params or {})

    chaves_float = (
        "q_init", "xr", "a_nom", "e_nom", "tau_e", "t_pert", "da_pert",
        "ec_min", "ec_max", "t_end", "dt", "measurement_noise_std",
    )
    for chave in chaves_float:
        p[chave] = float(p[chave])

    if not all(np.isfinite(p[chave]) for chave in chaves_float):
        raise ValueError("Todos os parâmetros do sistema devem ser números finitos.")

    if not 0.0 <= p["q_init"] <= Q_MAX:
        raise ValueError(f"q_init deve estar entre 0 e {Q_MAX:.0f} MB.")
    if not 0.0 <= p["xr"] <= p["q_init"]:
        raise ValueError("xr deve estar entre 0 e q_init para manter a referência fisica.")
    if p["tau_e"] <= 0.0:
        raise ValueError("tau_e deve ser positivo.")
    if p["t_end"] <= 0.0:
        raise ValueError("t_end deve ser positivo.")
    if p["dt"] <= 0.0:
        raise ValueError("dt deve ser positivo.")
    if not 0.0 <= p["t_pert"] <= p["t_end"]:
        raise ValueError("t_pert deve estar entre zero e o tempo total da simulacao.")
    if p["ec_max"] <= p["ec_min"]:
        raise ValueError("ec_max deve ser maior que ec_min.")
    if not p["ec_min"] <= p["e_nom"] <= p["ec_max"]:
        raise ValueError("e_nom deve estar dentro dos limites de atuacao.")
    if p["a_nom"] < 0.0 or p["a_nom"] + p["da_pert"] < 0.0:
        raise ValueError("As taxas de entrada devem ser nao negativas.")
    if not np.isclose(p["a_nom"], p["e_nom"], atol=1e-9):
        raise ValueError("Para manter o equilibrio nominal, a_nom deve ser igual a e_nom.")
    if p["measurement_noise_std"] < 0.0:
        raise ValueError("O desvio-padrao do ruido nao pode ser negativo.")

    p["random_seed"] = int(p["random_seed"])
    return p

# Executa a simulacao com saturacao e anti-windup
# O comando e_c e mantido constante durante cada passo dt, A integral da taxa efetiva
# e usada no balanco de ocupacao, reduzindo o erro numerico em relacao à integracao explicita de Euler
def simular_com_parametros(ctrl_type: str, gains: Optional[dict] = None,
    params: Optional[dict] = None,) -> dict:
    nome = _validar_controlador(ctrl_type)
    g = _ganhos(nome, gains)
    p = _validar_parametros(params or {})

    q_init = p["q_init"]
    xr = p["xr"]
    a_nom = p["a_nom"]
    e_nom = p["e_nom"]
    tau_e = p["tau_e"]
    t_pert = p["t_pert"]
    da_pert = p["da_pert"]
    ec_min = p["ec_min"]
    ec_max = p["ec_max"]
    dt = p["dt"]
    t_end = p["t_end"]

    # Garante que o ultimo ponto nao ultrapasse o horizonte solicitado.
    n_steps = int(np.floor(t_end / dt + 1e-12)) + 1
    t = np.arange(n_steps, dtype=float) * dt
    if t[-1] < t_end - 1e-10:
        t = np.append(t, t_end)
        n_steps += 1

    x = np.zeros(n_steps, dtype=float)
    q = np.zeros(n_steps, dtype=float)
    a = np.zeros(n_steps, dtype=float)
    ec = np.zeros(n_steps, dtype=float)
    e = np.zeros(n_steps, dtype=float)
    x_measured = np.zeros(n_steps, dtype=float)
    measurement_noise = np.zeros(n_steps, dtype=float)

    rng = np.random.default_rng(p["random_seed"])
    noise_std = p["measurement_noise_std"]
    if noise_std > 0.0:
        measurement_noise[:] = rng.normal(0.0, noise_std, size=n_steps)

    z_i = 0.0
    d_state = 0.0
    kp, ki, kd, n_filter = g["kp"], g["ki"], g["kd"], g["n"]
    u_min, u_max = ec_min - e_nom, ec_max - e_nom
    alpha = -np.expm1(-dt / tau_e)

    q[0] = q_init
    e[0] = e_nom
    x_measured[0] = x[0] + measurement_noise[0]
    erro_anterior = xr - x_measured[0]

    for k in range(n_steps - 1):
        tk = t[k]
        dt_k = float(t[k + 1] - t[k])
        alpha_k = -np.expm1(-dt_k / tau_e)

        a_k = a_nom + (da_pert if tk >= t_pert else 0.0)
        a[k] = a_k

        # Medicao incremental: x = q_init - q.
        x_measured[k] = x[k] + measurement_noise[k]
        erro = xr - x_measured[k]
        derivada_erro = (erro - erro_anterior) / dt_k
        erro_anterior = erro

        if nome in ("PD", "PID") and kd != 0.0:
            tau_d = 1.0 / n_filter
            alpha_d = -np.expm1(-dt_k / tau_d)
            d_state += alpha_d * (derivada_erro - d_state)

        if nome in ("PI", "PID"):
            z_candidato = z_i + erro * dt_k
            u_nao_saturado = kp * erro + ki * z_candidato + kd * d_state
        else:
            z_candidato = z_i
            u_nao_saturado = kp * erro + kd * d_state

        u_saturado = float(np.clip(u_nao_saturado, u_min, u_max))

        # Anti-windup por clamping: integra quando nao ha saturacao ou quando
        # o erro conduz a saida de volta para a regiao nao saturada.
        if nome in ("PI", "PID"):
            dentro_dos_limites = (u_min <= u_nao_saturado <= u_max)
            saindo_da_saturacao = (
                (u_nao_saturado > u_max and erro < 0.0)
                or (u_nao_saturado < u_min and erro > 0.0)
            )
            if dentro_dos_limites or saindo_da_saturacao:
                z_i = z_candidato

        ec_k = float(np.clip(e_nom + u_saturado, ec_min, ec_max))
        e_k = float(np.clip(e[k], ec_min, ec_max))
        ec[k] = ec_k
        e[k] = e_k

        # Solucao exata do atuador para e_c constante em [t_k, t_(k+1)].
        e_next = e_k + alpha_k * (ec_k - e_k)
        integral_e = e_k * dt_k + (ec_k - e_k) * (dt_k - tau_e * alpha_k)

        # Integra tambem uma perturbacao que comece no meio do intervalo.
        # Assim, t_pert nao precisa ser multiplo exato de dt.
        t_next = float(t[k + 1])
        trecho_nominal = max(0.0, min(t_next, t_pert) - tk)
        trecho_perturbado = max(0.0, dt_k - trecho_nominal)
        integral_a = (a_nom * trecho_nominal
                      + (a_nom + da_pert) * trecho_perturbado)

        # Balanco: dx/dt = e-a; q=q_init-x.
        x_next = x[k] + integral_e - integral_a
        q_next = q_init - x_next

        # Limites fisicos de ocupacao.
        q_next = float(np.clip(q_next, 0.0, Q_MAX))
        x_next = q_init - q_next
        e_next = float(np.clip(e_next, ec_min, ec_max))

        x[k + 1] = x_next
        q[k + 1] = q_next
        e[k + 1] = e_next

    # ultimo ponto: o comando calculado no intervalo anterior e mantido.
    t_last = float(t[-1])
    a[-1] = a_nom + (da_pert if t_last >= t_pert else 0.0)
    ec[-1] = ec[-2] if n_steps > 1 else e_nom
    e[-1] = float(np.clip(e[-1], ec_min, ec_max))
    q[-1] = float(np.clip(q_init - x[-1], 0.0, Q_MAX))
    x[-1] = q_init - q[-1]
    x_measured[-1] = x[-1] + measurement_noise[-1]

    return {
        "t": t,
        "x": x,
        "x_measured": x_measured,
        "measurement_noise": measurement_noise,
        "q": q,
        "a": a,
        "ec": ec,
        "e": e,
        "xr": xr,
        "q_init": q_init,
        "q_desired": q_init - xr,
        "t_pert": t_pert,
        "da_pert": da_pert,
        "a_nom": a_nom,
        "e_nom": e_nom,
        "tau_e": tau_e,
        "ec_min": ec_min,
        "ec_max": ec_max,
        "params": p,
        "gains": g,
        "ctrl_type": nome,
    }


def simulate_controller(ctrl_type: str, gains: Optional[dict] = None,
    params: Optional[dict] = None,) -> dict:
    return simular_com_parametros(ctrl_type, gains, params)

# Indicadores de desempenho
def _tempo_cruzamento(t: np.ndarray, y: np.ndarray, nivel: float) -> float:
    indices = np.flatnonzero(y >= nivel)
    if not len(indices):
        return float("nan")
    i = int(indices[0])
    if i == 0:
        return float(t[0])
    y0, y1 = float(y[i - 1]), float(y[i])
    t0, t1 = float(t[i - 1]), float(t[i])
    if y1 == y0:
        return t1
    fracao = (nivel - y0) / (y1 - y0)
    return t0 + fracao * (t1 - t0)

# Calcula metricas da resposta antes e depois da perturbacao
def compute_metrics(sim: dict, ctrl_type: Optional[str] = None) -> dict:
    t = np.asarray(sim["t"], dtype=float)
    x = np.asarray(sim["x"], dtype=float)
    xr = float(sim.get("xr", XR_TARGET))
    t_pert = float(sim.get("t_pert", T_PERT))

    pre_mask = t <= t_pert + 1e-12
    t_pre, x_pre = t[pre_mask], x[pre_mask]

    if xr > 0.0 and len(t_pre):
        t10 = _tempo_cruzamento(t_pre, x_pre, 0.10 * xr)
        t90 = _tempo_cruzamento(t_pre, x_pre, 0.90 * xr)
        tr = float(t90 - t10) if np.isfinite(t10) and np.isfinite(t90) else float("nan")
        os_pct = float(max(0.0, (np.max(x_pre) - xr) / xr * 100.0))

        banda = 0.02 * abs(xr)
        fora = np.flatnonzero(np.abs(x_pre - xr) > banda)
        if not len(fora):
            ts = 0.0
        elif int(fora[-1]) + 1 < len(t_pre):
            ts = float(t_pre[int(fora[-1]) + 1])
        else:
            ts = float("nan")
    else:
        tr = ts = os_pct = float("nan")

    janela_pre = (t >= max(float(t[0]), t_pert - 5.0)) & (t < t_pert)
    if not np.any(janela_pre):
        janela_pre = pre_mask
    ess_pre = (
        float(np.mean(np.abs(xr - x[janela_pre])))
        if np.any(janela_pre) else float("nan")
    )

    janela_final = t >= max(float(t[0]), float(t[-1]) - 5.0)
    ess_end = float(np.mean(np.abs(xr - x[janela_final])))

    # Primeiro instante pos-perturbacao a partir do qual a resposta permanece
    # dentro da banda de ±2% ate o final da simulacao.
    banda = 0.02 * abs(xr)
    pos = np.flatnonzero(t >= t_pert - 1e-12)
    t_rec = float("nan")
    if len(pos):
        dentro = np.abs(x[pos] - xr) <= banda
        sufixos_dentro = np.logical_and.accumulate(dentro[::-1])[::-1]
        candidatos = np.flatnonzero(sufixos_dentro)
        if len(candidatos):
            t_rec = float(t[pos[int(candidatos[0])]] - t_pert)

    ec = np.asarray(sim["ec"], dtype=float)
    e = np.asarray(sim["e"], dtype=float)
    ec_min = float(sim.get("ec_min", EC_MIN))
    ec_max = float(sim.get("ec_max", EC_MAX))
    margem_tol = 1e-6
    saturado = (ec <= ec_min + margem_tol) | (ec >= ec_max - margem_tol)

    result = {
        "tr": tr,
        "ts": ts,
        "os": os_pct,
        "ess_pre": ess_pre,
        "ess_end": ess_end,
        "t_rec": t_rec,
        "ec_max": float(np.max(ec)),
        "ec_min": float(np.min(ec)),
        "e_max": float(np.max(e)),
        "e_min": float(np.min(e)),
        "saturation_fraction": float(np.mean(saturado)),
    }

    nome = ctrl_type or sim.get("ctrl_type")
    if nome:
        try:
            ganhos = sim.get("gains", None)
            tau_e = float(sim.get("tau_e", TAU_E))

            polos = closed_loop_poles(nome, ganhos, tau_e=tau_e,)
            malha_aberta = build_open_loop(nome, ganhos, tau_e=tau_e,)[1]

            gm, pm, *_ = margins_from_ol(malha_aberta)
            result.update({
                "stable": bool(np.all(np.real(polos) < -1e-9)),
                "poles": polos,
                "gm": gm,
                "pm": pm,
            })
        except (ValueError, TypeError, np.linalg.LinAlgError):
            result.update({"stable": False, "poles": np.array([]), "gm": np.nan, "pm": np.nan})

    return result


# Analise proporcional, LGR, Bode e figuras
def proportional_analysis(k_values=(0.05, 0.125, 0.5, 2.0)):
    k_critico = 1.0 / (4.0 * TAU_E)
    print("\n=== ANaLISE DO CONTROLADOR P ===")
    print(f"Equacao caracteristica: {TAU_E:g}s² + s + Kp = 0")
    print("Routh-Hurwitz: estavel para Kp > 0.")
    print(f"Resposta nao oscilatoria: 0 < Kp <= {k_critico:.4f}.")
    print("\nKp       Polos                         wn [rad/s]  zeta")
    for ganho in k_values:
        ganho = float(ganho)
        polos = np.roots([TAU_E, 1.0, ganho])
        wn = np.sqrt(ganho / TAU_E) if ganho > 0 else np.nan
        zeta = 1.0 / (2.0 * np.sqrt(ganho * TAU_E)) if ganho > 0 else np.nan
        print(
            f"{ganho:<8.3f} {np.array2string(polos, precision=4):<28} "
            f"{wn:<11.4f} {zeta:.4f}"
        )
    return k_critico

# Traca o LGR numerico de D(s)+K*N(s), para K >= 0
def plot_root_locus(ax, malha_aberta, title: str, gains=None):
    if gains is None:
        gains = np.concatenate(([0.0], np.logspace(-3, 3, 500)))

    num = np.asarray(malha_aberta.num, dtype=float).ravel()
    den = np.asarray(malha_aberta.den, dtype=float).ravel()
    tamanho = max(len(num), len(den))
    num = np.pad(num, (tamanho - len(num), 0))
    den = np.pad(den, (tamanho - len(den), 0))

    raizes = []
    for ganho in gains:
        polinomio = den + float(ganho) * num
        raizes.append(np.roots(polinomio))
    raizes = np.asarray(raizes, dtype=complex)

    # Mantem a identificacao visual dos ramos por associacao de menor distancia.
    from scipy.optimize import linear_sum_assignment

    ordenadas = np.empty_like(raizes)
    ordenadas[0] = raizes[0]
    for i in range(1, len(gains)):
        anteriores = ordenadas[i - 1]
        atuais = raizes[i]
        linhas, colunas = linear_sum_assignment(
            np.abs(anteriores[:, None] - atuais[None, :])
        )
        ordenadas[i, linhas] = atuais[colunas]

    for ramo in range(ordenadas.shape[1]):
        ax.plot(ordenadas[:, ramo].real, ordenadas[:, ramo].imag, linewidth=1.0)

    polos_ol = np.roots(den)
    ax.plot(polos_ol.real, polos_ol.imag, "x", markersize=8, label="Polos de malha aberta")
    zeros_ol = np.roots(num) if np.any(np.abs(num) > 0.0) else np.array([])
    if len(zeros_ol):
        ax.plot(
            zeros_ol.real, zeros_ol.imag, "o", markerfacecolor="none",
            markersize=7, label="Zeros de malha aberta"
        )
    ax.axhline(0.0, linewidth=0.7, color="black")
    ax.axvline(0.0, linestyle="--", linewidth=0.8, color="black")
    ax.set_title(title)
    ax.set_xlabel("Parte real [1/s]")
    ax.set_ylabel("Parte imaginaria [rad/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)


def _salvar_tabela_comparativa(metrics: dict, output_path: Path):
    campos = [
        "controlador", "kp", "ki", "kd", "n", "estavel", "polos_mf",
        "tr_s", "ts_s", "sobressinal_pct", "erro_pre_mb", "erro_final_mb",
        "recuperacao_s", "margem_ganho_db", "margem_fase_deg",
        "ec_min_mb_s", "ec_max_mb_s", "e_min_mb_s", "e_max_mb_s",
        "fracao_saturada",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=campos, delimiter=";")
        writer.writeheader()
        for nome in ("P", "PI", "PD", "PID"):
            m = metrics[nome]
            g = GANHOS_PADRAO[nome]
            polos = np.asarray(m.get("poles", []), dtype=complex)
            writer.writerow({
                "controlador": nome,
                "kp": g["kp"], "ki": g["ki"], "kd": g["kd"], "n": g["n"],
                "estavel": m.get("stable", False),
                "polos_mf": ", ".join(f"{p.real:.5g}{p.imag:+.5g}j" for p in polos),
                "tr_s": m["tr"], "ts_s": m["ts"],
                "sobressinal_pct": m["os"],
                "erro_pre_mb": m["ess_pre"], "erro_final_mb": m["ess_end"],
                "recuperacao_s": m["t_rec"],
                "margem_ganho_db": m.get("gm", np.nan),
                "margem_fase_deg": m.get("pm", np.nan),
                "ec_min_mb_s": m["ec_min"], "ec_max_mb_s": m["ec_max"],
                "e_min_mb_s": m["e_min"], "e_max_mb_s": m["e_max"],
                "fracao_saturada": m["saturation_fraction"],
            })

# Ensaio ilustrativo da sensibilidade ao ruido na medicao de x.
# Os dois graficos sao salvos em arquivos separados para uso direto no relatorio.
def generate_noise_analysis(
    output_dir="data",
    ctrl_type="PID",
    noise_levels=(0.0, 1.0, 3.0, 5.0),
):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    nome = _validar_controlador(ctrl_type)

    simulacoes = []
    for sigma in noise_levels:
        params = dict(PARAMS_PADRAO)
        params["measurement_noise_std"] = float(sigma)
        params["random_seed"] = RANDOM_SEED
        simulacoes.append((float(sigma), simulate_controller(nome, GANHOS_PADRAO[nome], params)))

    # Ruido na reducao medida.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for sigma, sim in simulacoes:
        ax.plot(
            sim["t"], sim["x_measured"], linewidth=1.0,
            label=f"σ = {sigma:g} MB",
        )
    ax.axhline(XR_TARGET, color="black", linestyle="--", linewidth=0.9, label="Referência")
    ax.axvline(T_PERT, color="gray", linestyle=":", linewidth=0.9, label="Perturbação")
    ax.set_title(f"Sensibilidade ao ruído de medição — controlador {nome}")
    ax.set_xlabel("Tempo [s]")
    ax.set_ylabel("Redução medida [MB]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(out / "ruido_medicao_x.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Efeito do ruido sobre a taxa de remocao solicitada.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for sigma, sim in simulacoes:
        ax.plot(
            sim["t"], sim["ec"], linewidth=1.0,
            label=f"σ = {sigma:g} MB",
        )
    ax.axvline(T_PERT, color="gray", linestyle=":", linewidth=0.9, label="Perturbação")
    ax.axhline(EC_MIN, color="red", linestyle=":", linewidth=0.8, label="Limite inferior")
    ax.axhline(EC_MAX, color="red", linestyle="--", linewidth=0.8, label="Limite superior")
    ax.set_title(f"Comando de remoção sob ruído — controlador {nome}")
    ax.set_xlabel("Tempo [s]")
    ax.set_ylabel("Remoção solicitada [MB/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(out / "ruido_medicao_ec.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Gera os graficos em arquivos individuais, alem da tabela CSV comparativa.
def generate_analysis_plots(output_dir="data", csv_output_dir="data"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_out = Path(csv_output_dir)
    csv_out.mkdir(parents=True, exist_ok=True)

    nomes = ["P", "PI", "PD", "PID"]
    sims = {nome: simulate_controller(nome) for nome in nomes}
    metrics = {nome: compute_metrics(sims[nome], nome) for nome in nomes}
    cores = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Resposta temporal: reducao da ocupacao.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, nome in enumerate(nomes):
        sim = sims[nome]
        ax.plot(sim["t"], sim["x"], color=cores[i % len(cores)], label=nome)
    ax.axhline(XR_TARGET, color="black", linestyle="--", linewidth=1.0, label="Referência")
    ax.axvline(T_PERT, color="gray", linestyle=":", linewidth=1.0, label="Perturbação")
    ax.set_title("Redução da ocupação")
    ax.set_xlabel("Tempo [s]")
    ax.set_ylabel("Redução x(t) [MB]")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "simulacao_reducao_x.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Resposta temporal: ocupacao fisica do cache.
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    q_ref = Q_INIT - XR_TARGET
    for i, nome in enumerate(nomes):
        sim = sims[nome]
        ax.plot(sim["t"], sim["q"], color=cores[i % len(cores)], label=nome)
    ax.axhline(q_ref, color="black", linestyle="--", linewidth=1.0,
               label=f"Referência ({q_ref:.0f} MB)")
    ax.axhline(Q_MAX, color="red", linestyle=":", linewidth=0.9, label="Capacidade máxima")
    ax.axvline(T_PERT, color="gray", linestyle=":", linewidth=1.0, label="Perturbação")
    ax.set_title("Ocupação física do cache")
    ax.set_xlabel("Tempo [s]")
    ax.set_ylabel("Ocupação q(t) [MB]")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "simulacao_ocupacao_q.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Resposta temporal: taxas solicitada e efetiva do atuador.
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for i, nome in enumerate(nomes):
        sim = sims[nome]
        cor = cores[i % len(cores)]
        ax.plot(sim["t"], sim["ec"], color=cor, linestyle="-",
                label=f"{nome}: solicitada")
        ax.plot(sim["t"], sim["e"], color=cor, linestyle="--", alpha=0.85,
                label=f"{nome}: efetiva")
    ax.axhline(EC_MIN, color="red", linestyle=":", linewidth=0.8, label="Limite inferior")
    ax.axhline(EC_MAX, color="red", linestyle="--", linewidth=0.8, label="Limite superior")
    ax.axvline(T_PERT, color="gray", linestyle=":", linewidth=1.0, label="Perturbação")
    ax.set_title("Taxas de remoção solicitada e efetiva")
    ax.set_xlabel("Tempo [s]")
    ax.set_ylabel("Remoção [MB/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "simulacao_remocao_ec_e.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Lugar geometrico das raizes
    for nome in nomes:
        _, malha = build_open_loop(nome)
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        plot_root_locus(ax, malha, f"LGR — sistema compensado ({nome})")
        fig.tight_layout()
        fig.savefig(out / f"lgr_{nome.lower()}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Diagramas de Bode
    for nome in nomes:
        _, malha = build_open_loop(nome)
        gm, pm, w, magnitude, fase = margins_from_ol(malha)
        fig, (axm, axp) = plt.subplots(2, 1, figsize=(8.0, 5.8), sharex=True)
        axm.semilogx(w, magnitude)
        axm.axhline(0.0, color="red", linestyle="--", linewidth=0.9)
        axm.set_ylabel("Magnitude [dB]")
        axm.set_title(f"Bode — {nome} | MF = {pm:.2f}° | MG = {_fmt_num(gm)} dB")
        axm.grid(True, which="both", alpha=0.3)
        axp.semilogx(w, fase)
        axp.axhline(-180.0, color="red", linestyle="--", linewidth=0.9)
        axp.set_xlabel("Frequência [rad/s]")
        axp.set_ylabel("Fase [graus]")
        axp.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"bode_{nome.lower()}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    _salvar_tabela_comparativa(metrics, csv_out / "comparacao_controladores.csv")
    generate_noise_analysis(out)

    arquivos_gerados = sorted(p.name for p in out.glob("*.png"))
    print(f"\nFiguras salvas em: {out.resolve()}")
    for nome_arquivo in arquivos_gerados:
        print(f"  - {nome_arquivo}")
    print(f"Tabela CSV salva em: {(csv_out / 'comparacao_controladores.csv').resolve()}")
    return sims, metrics

def _fmt_num(valor, casas=2):
    if valor is None or not np.isfinite(valor):
        return "N/A" if not np.isinf(valor) else "∞"
    return f"{valor:.{casas}f}"


def main():
    print("=== SISTEMA CACHE ===")
    print(f"G(s) = 1 / ({TAU_E:g}s² + s)")
    print("Polos de malha aberta:", G.poles)
    print("Zeros de malha aberta:", G.zeros)

    proportional_analysis()

    print("\n=== ANALISE DOS CONTROLADORES ===")
    for nome, ganhos in GANHOS_PADRAO.items():
        polos = closed_loop_poles(nome, ganhos)
        estavel = bool(np.all(np.real(polos) < -1e-9))
        _, malha = build_open_loop(nome, ganhos)
        gm, pm, *_ = margins_from_ol(malha)
        print(
            f"{nome:3s} | estavel: {estavel!s:5s} | polos MF: {np.round(polos, 4)} | "
            f"MG: {_fmt_num(gm)} dB | MF: {_fmt_num(pm)}° | ganhos: {ganhos}"
        )

    sims, metrics = generate_analysis_plots()

    print("\n=== COMPARACAO DE DESEMPENHO ===")
    print(
        "Ctrl | Estavel | tr [s] | ts [s] | OS [%] | erro pre [MB] | "
        "erro final [MB] | t_rec [s] | ec max. | e max. [MB/s]"
    )
    for nome in ("P", "PI", "PD", "PID"):
        m = metrics[nome]
        print(
            f"{nome:4s} | {str(m['stable']):7s} | {_fmt_num(m['tr']):>6s} | "
            f"{_fmt_num(m['ts']):>6s} | {_fmt_num(m['os']):>6s} | "
            f"{_fmt_num(m['ess_pre']):>13s} | {_fmt_num(m['ess_end']):>14s} | "
            f"{_fmt_num(m['t_rec']):>8s} | {_fmt_num(m['ec_max']):>7s} | "
            f"{_fmt_num(m['e_max']):>7s}"
        )

    print("\nExecução concluída. Consulte as pastas data/ e data/.")

if __name__ == "__main__":
    main()
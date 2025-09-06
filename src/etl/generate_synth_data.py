# src/etl/generate_synth_data.py
import os
import io
import zipfile
import random
import json
from datetime import datetime, date, timedelta
import numpy as np
import pandas as pd
import requests

# --------------------------
# Parâmetros principais
# --------------------------
START = pd.Timestamp("2024-08-01")
END   = pd.Timestamp("2025-07-31")
np.random.seed(42)
random.seed(42)

DATA_DIR = os.path.join("data", "raw")
os.makedirs(DATA_DIR, exist_ok=True)

# --------------------------
# Utilidades de data
# --------------------------
def brazil_bdays(start, end):
    # dias úteis simplificado: segunda-sexta; feriados cobertos pelo calendar.csv
    return pd.date_range(start, end, freq="B")

def month_bounds(start, end):
    months = pd.period_range(start, end, freq="M")
    return [(m.start_time.normalize(), m.end_time.normalize()) for m in months]

def weighted_random_split(total, n, min_each=1000.0):
    rnd = np.random.rand(n); rnd = rnd / rnd.sum()
    vals = (rnd * (total - n*min_each)) + min_each
    return vals

# --------------------------
# Macro: BCB (CDI/SELIC/IPCA)
# --------------------------
def fetch_bcb_series(code, start_date, end_date):
    base = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
    params = {
        "formato": "json",
        "dataInicial": start_date.strftime("%d/%m/%Y"),
        "dataFinal": end_date.strftime("%d/%m/%Y"),
    }
    r = requests.get(base, params=params, timeout=30)
    r.raise_for_status()
    out = pd.DataFrame(r.json())
    if out.empty:
        return out
    out["data"] = pd.to_datetime(out["data"], dayfirst=True)
    out["valor"] = pd.to_numeric(out["valor"].str.replace(",", "."), errors="coerce")
    return out

def build_macro(start, end):
    # IPCA mensal (% m/m): série SGS 433
    ipca_m = fetch_bcb_series(433, start, end)
    # CDI acumulado no mês (% a.m.): SGS 4391
    cdi_m  = fetch_bcb_series(4391, start, end)
    # Selic acumulada no mês anualizada (base 252) (% a.a.): SGS 4189
    selic_aa_m = fetch_bcb_series(4189, start, end)

    # padroniza para o 1º dia do mês
    ipca_m["date"] = ipca_m["data"].dt.to_period("M").dt.to_timestamp()
    cdi_m["date"]  = cdi_m["data"].dt.to_period("M").dt.to_timestamp()
    selic_aa_m["date"] = selic_aa_m["data"].dt.to_period("M").dt.to_timestamp()

    ipca_m = ipca_m.groupby("date", as_index=False)["valor"].last().rename(columns={"valor":"ipca_mom"})
    cdi_m  = cdi_m.groupby("date",  as_index=False)["valor"].last().rename(columns={"valor":"cdi_mom_pct"})
    selic_aa_m = selic_aa_m.groupby("date", as_index=False)["valor"].last().rename(columns={"valor":"selic_aa"})

    # CDI % a.m. → anualizado % a.a.
    cdi_m["cdi_aa"] = (1.0 + cdi_m["cdi_mom_pct"]/100.0)**12 - 1.0
    cdi_m["cdi_aa"] = cdi_m["cdi_aa"] * 100.0

    macro = (
        ipca_m.merge(cdi_m[["date","cdi_aa"]], on="date", how="outer")
              .merge(selic_aa_m[["date","selic_aa"]], on="date", how="outer")
              .sort_values("date")
    )

    # janela do projeto
    macro = macro[(macro["date"]>=pd.Timestamp(START.to_period("M").start_time)) &
                  (macro["date"]<=pd.Timestamp(END.to_period("M").start_time))]

    for c in ["cdi_aa","selic_aa","ipca_mom"]:
        if c not in macro.columns:
            macro[c] = np.nan

    return macro[["date","cdi_aa","selic_aa","ipca_mom"]]

# --------------------------
# Calendário (dias úteis / fim de mês)
# --------------------------
def build_calendar(start, end):
    all_days = pd.date_range(start, end, freq="D")
    bdays = set(pd.date_range(start, end, freq="B").date)
    cal = pd.DataFrame({"date": all_days})
    cal["dia_util"] = cal["date"].dt.date.map(lambda d: 1 if d in bdays else 0)
    cal["fim_de_mes"] = (cal["date"] == cal["date"] + pd.offsets.MonthEnd(0)).astype(int)
    return cal

# --------------------------
# Dados sintéticos AR/AP
# --------------------------
CLIENTES = [f"C{str(i).zfill(4)}" for i in range(1, 101)]
FORNEC  = [f"F{str(i).zfill(4)}" for i in range(1, 81)]
CANAIS  = ["ecommerce","inside_sales","field","marketplace"]
FPAGTO  = ["boleto","pix","cartao","ted"]

def synth_ar_ap(start, end, ar_total_mensal=10_000_000, ap_total_mensal=7_000_000):
    ar_rows, ap_rows = [], []
    for (m_start, m_end) in month_bounds(start, end):
        # AR: ~R$10 mi/mês
        n_inv = np.random.randint(120, 220)
        valores = weighted_random_split(ar_total_mensal, n_inv, min_each=5_000.0)
        emissoes = pd.to_datetime(np.random.randint(m_start.value//10**9, m_end.value//10**9, n_inv), unit="s").normalize()
        vencimentos = emissoes + pd.to_timedelta(np.random.randint(10, 45, n_inv), unit="D")
        for i in range(n_inv):
            ar_rows.append({
                "invoice_id": f"AR{m_start.strftime('%Y%m')}-{i+1:04d}",
                "cliente_id": random.choice(CLIENTES),
                "emissao": emissoes[i].date().isoformat(),
                "vencimento": vencimentos[i].date().isoformat(),
                "valor_bruto": round(float(valores[i]), 2),
                "desconto_pct": round(float(np.random.choice([0, 1, 2, 3])), 2),
                "canal": random.choice(CANAIS),
                "forma_pagto": random.choice(FPAGTO),
            })
        # AP: ~R$7 mi/mês
        n_bills = np.random.randint(100, 180)
        valores_b = weighted_random_split(ap_total_mensal, n_bills, min_each=4_000.0)
        emissoes_b = pd.to_datetime(np.random.randint(m_start.value//10**9, m_end.value//10**9, n_bills), unit="s").normalize()
        vencimentos_b = emissoes_b + pd.to_timedelta(np.random.randint(5, 40, n_bills), unit="D")
        for i in range(n_bills):
            ap_rows.append({
                "bill_id": f"AP{m_start.strftime('%Y%m')}-{i+1:04d}",
                "fornecedor_id": random.choice(FORNEC),
                "emissao": emissoes_b[i].date().isoformat(),
                "vencimento": vencimentos_b[i].date().isoformat(),
                "valor_bruto": round(float(valores_b[i]), 2),
                "multa_pct": round(float(np.random.choice([0, 2, 5])), 2),
                "juros_pct": round(float(np.random.uniform(0.0, 4.0)), 2),
                "condicao_pagto": random.choice(["15DD","21DD","28DD","35DD"]),
            })
    ar_df = pd.DataFrame(ar_rows)
    ap_df = pd.DataFrame(ap_rows)
    return ar_df, ap_df

def synth_payments_from_docs(ar_df, ap_df):
    # Recebimentos de AR
    pay_rows = []
    for _, r in ar_df.iterrows():
        due = pd.to_datetime(r["vencimento"])
        shift = int(np.random.choice([-5,-2,0,1,3,7,15], p=[0.05,0.1,0.45,0.2,0.1,0.08,0.02]))
        pay_date = (due + pd.Timedelta(days=shift)).date().isoformat()
        bruto = r["valor_bruto"]
        desc = r.get("desconto_pct", 0.0) or 0.0
        valor_pago = round(float(bruto * (1.0 - desc/100.0)), 2)
        pay_rows.append({
            "recebimento_id": f"RCB-{r['invoice_id']}",
            "invoice_id": r["invoice_id"],
            "data_pagto": pay_date,
            "valor_pago": valor_pago,
            "meio": r["forma_pagto"],
        })
    ar_pay = pd.DataFrame(pay_rows)

    # Pagamentos de AP
    out_rows = []
    for _, r in ap_df.iterrows():
        due = pd.to_datetime(r["vencimento"])
        shift = int(np.random.choice([-5,-2,0,1,3,10], p=[0.05,0.1,0.55,0.15,0.1,0.05]))
        pay_date = (due + pd.Timedelta(days=shift)).date().isoformat()
        bruto = r["valor_bruto"]
        mult = r.get("multa_pct", 0.0) or 0.0
        jur  = r.get("juros_pct", 0.0) or 0.0
        delta = (pd.to_datetime(pay_date) - due).days
        fator = 1.0
        if delta > 0:
            fator *= (1.0 + mult/100.0)
            fator *= (1.0 + jur/100.0)**(delta/30.0)
        elif delta < 0:
            fator *= (1.0 - min(0.03, abs(delta)*0.0008))
        valor_pago = round(float(bruto * fator), 2)
        out_rows.append({
            "pagamento_id": f"PG-{r['bill_id']}",
            "bill_id": r["bill_id"],
            "data_pagto": pay_date,
            "valor_pago": valor_pago,
            "meio": random.choice(["boleto","pix","ted"]),
        })
    ap_pay = pd.DataFrame(out_rows)
    return ar_pay, ap_pay

def extra_cash_movements(start, end):
    rows = []
    for d in pd.date_range(start, end, freq="B"):
        if np.random.rand() < 0.06:
            rows.append({"data": d.date().isoformat(),"descricao":"Taxa bancária","valor": round(-np.random.uniform(500, 5000),2), "tipo":"OUT"})
        if np.random.rand() < 0.05:
            rows.append({"data": d.date().isoformat(),"descricao":"Receita financeira","valor": round(np.random.uniform(500, 7000),2), "tipo":"IN"})
    return pd.DataFrame(rows)

def bank_limits():
    rows = [
        {"produto":"Antecipacao_Recebiveis","limite_total":15_000_000,"custo_aa":22.0,"saldo_utilizado":2_500_000,"validade":"2025-12-31"},
        {"produto":"Conta_Garantida","limite_total":6_000_000,"custo_aa":28.0,"saldo_utilizado":1_200_000,"validade":"2025-12-31"},
        {"produto":"Capital_de_Giro","limite_total":8_000_000,"custo_aa":25.0,"saldo_utilizado":0,"validade":"2026-03-31"},
    ]
    return pd.DataFrame(rows)

def write_csv(df, name):
    path = os.path.join(DATA_DIR, name)
    df.to_csv(path, index=False, encoding="utf-8")
    print("Wrote:", path)

def maybe_load_zip(zip_path):
    if not os.path.exists(zip_path):
        return False
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DATA_DIR)
    print("ZIP encontrado, arquivos extraídos em", DATA_DIR)
    return True

def main():
    zip_ok = maybe_load_zip(os.path.join("data","input.zip"))
    if not zip_ok:
        print("Sem ZIP local → gerando dados sintéticos e macro real (BCB).")
        # calendário
        cal = build_calendar(START, END)
        write_csv(cal, "calendar.csv")

        # macro (BCB)
        macro = build_macro(START, END)
        write_csv(macro, "macro.csv")

        # AR/AP docs
        ar_df, ap_df = synth_ar_ap(START, END, 10_000_000, 7_000_000)
        write_csv(ar_df, "ar_invoices.csv")
        write_csv(ap_df, "ap_bills.csv")

        # pagamentos
        ar_pay, ap_pay = synth_payments_from_docs(ar_df, ap_df)
        write_csv(ar_pay, "ar_payments.csv")
        write_csv(ap_pay, "ap_payments.csv")

        # movimentos caixa extras
        cm = extra_cash_movements(START, END)
        write_csv(cm, "cash_movements.csv")

        # limites bancários
        bl = bank_limits()
        write_csv(bl, "bank_limits.csv")
    else:
        print("Dados vindos do ZIP. Nenhuma geração realizada.")

if __name__ == "__main__":
    main()

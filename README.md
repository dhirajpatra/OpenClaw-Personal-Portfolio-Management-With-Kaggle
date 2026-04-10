# OpenClaw Personal Portfolio Management With Kaggle

**What we want to build:** A personal financial portfolio dashboard on Kaggle, powered by OpenClaw (open-source LLM + agent tooling), that gives you a unified view across Indian investment instruments — MF, Equity, FD, NPS, PPF, etc. — with intelligent analysis.

Let me diagram the full architecture first:Click any box to deep-dive into that component. Here's the full plan in plain language:

**What we want to accomplish**

Build a personal financial intelligence system on Kaggle that acts as your AI-powered portfolio advisor — you ask it questions in natural language and it answers from your actual data.

**The five layers**

The data layer ingests all your instruments: MF (NAV history via AMFI or MFAPI), equity (NSE/BSE via `yfinance` or Zerodha Kite), FD/RD (manual), NPS (PFRDA CAS PDF), PPF (manual or portal export), bonds, and gold ETFs.

The Kaggle ETL layer (Python notebooks + Kaggle Datasets) cleans and standardises everything — computes XIRR for each instrument, normalises dates, and stores in a lightweight SQLite or a versioned CSV dataset.

The OpenClaw agent layer is where the AI lives. OpenClaw (being open-source, it runs on free Kaggle P100/T4 GPUs) orchestrates a local LLM (Mistral-7B or LLaMA-3 via Hugging Face), a RAG pipeline over your portfolio data (ChromaDB or FAISS as vector store), and custom tools — a tax calculator (LTCG/STCG rules, 80C deductions), a returns comparator, and a rebalancing advisor.

The analysis layer is what you can actually query: "What is my total net worth today?", "Which instrument gave the best CAGR over 5 years?", "How much tax will I pay if I redeem this MF?", "Am I on track for a ₹5Cr retirement corpus at 60?"

The output layer renders everything in a Gradio chat UI (hostable on Kaggle), Plotly dashboards, and auto-generated markdown/PDF reports — and Kaggle's scheduled notebook feature runs it weekly so data stays fresh.

**What makes Kaggle ideal for this**

Free GPU access for the LLM inference, persistent datasets for your portfolio data, Kaggle Secrets for any API keys (MFAPI, Zerodha), and no infra management. OpenClaw fits cleanly because it's designed for exactly this kind of agentic, tool-using, RAG-backed workflow on commodity hardware.

Perfect — all six instruments. Let me build the complete data ingestion notebook for you.The notebook is ready — 15 cells, fully structured. Here's how to use it:

**First run (one-time setup)**

Upload the notebook to Kaggle, run Cell 2 only — it generates 7 CSV templates in `/kaggle/working/`. Download them, fill with your actual data, then upload the filled CSVs as a new Kaggle Dataset called `my-portfolio`.

**What each instrument does**

Mutual Funds hit the free MFAPI (`api.mfapi.in`) using your AMFI code to fetch live NAV — no auth needed. Equity uses `yfinance` with NSE tickers (e.g. `RELIANCE.NS`). FD/RD computes exact compound interest with quarterly/monthly/annual options. NPS uses units × NAV you enter from your CAS statement. PPF projects maturity corpus using the current 7.1% rate. SGB fetches live gold spot price via Yahoo Finance and computes both price appreciation and the 2.5% coupon; Gold ETFs fetch their ticker price directly.

**Output you get**

`portfolio_master.csv` — a unified table with all holdings, CAGR, gain/loss, tax classification (LTCG/STCG/EEE), and notes. Plus an allocation pie chart and invested-vs-current bar chart saved as PNG.

**One thing to note on OpenClaw:** it's a relatively new open-source framework — verify it's available on Kaggle's pip registry before Notebook 2. If it's not yet indexed, the agent layer can be built identically using LangChain or LlamaIndex (same RAG + tools pattern) with a Mistral-7B or LLaMA-3 backbone from Hugging Face, which are definitely available on Kaggle GPUs.

Good — `openclaw` is on PyPI (latest `2026.3.20`) but it's a remote-agent orchestration framework built on top of `cmdop`, not a local LLM/RAG library. It won't run a local LLM on Kaggle GPUs. The right architecture for your use case is: **OpenClaw as the agent skill package** (your legal/finance tools layer) + **LangChain + HuggingFace** as the LLM/RAG backbone on Kaggle. This is actually the cleaner, production-grade approach.Notebook 2 is ready — 12 cells. Here's what was decided and why:

**On OpenClaw itself** — the PyPI package (`openclaw 2026.3.20`) is a remote agent orchestration framework built on `cmdop`, designed to connect to hosted machines, not to run local LLMs on Kaggle GPUs. So the architecture uses **OpenClaw's design pattern** — skill functions as typed tools, a router, RAG context injection — but implemented with LangChain + HuggingFace which actually runs on Kaggle T4/P100.

**The five finance tools built**

`portfolio_summary` — full net worth breakdown by instrument with allocation percentages. `tax_estimator` — covers LTCG/STCG for equity and MF using the Budget 2024 rates (12.5% LTCG above ₹1.25L, 20% STCG for equity), debt MF slab-rate rules (post Apr 2023), SGB maturity exemption, FD TDS logic, and EEE status for PPF/NPS. `goal_projector` — compound FV of lump sum + SIP annuity, with required SIP calculation to close any shortfall. `rebalance_advisor` — compares current equity/debt/gold buckets vs your target and suggests BUY/SELL amounts. `holding_detail` — fuzzy match on name or type for drill-down on any holding.

**The LLM** loads Mistral-7B-Instruct-v0.3 in 4-bit NF4 quantisation via `bitsandbytes` — fits in ~5.5 GB VRAM on a T4. The notebook auto-falls back to `microsoft/phi-2` on CPU if no GPU is available.

**The RAG layer** uses `paraphrase-multilingual-MiniLM-L12-v2` as the embedder (handles ₹ signs and Indian scheme names well) with ChromaDB as the vector store. Each query gets the top-5 most relevant portfolio chunks prepended before the agent reasons with tools.

The Gradio cell (Cell 9) is optional — run it at the end and it gives you a `share=True` public URL you can open from anywhere.

The metadata section got mangled. Let me rebuild the notebook properly using Python directly.Notebook 3 is ready — 8 cells, fully validated. Here's what's in each tab of the dashboard:

**Overview** — four live Plotly charts on load: allocation donut with net worth in the centre, invested vs current grouped bar per instrument type (green for gain, red for loss), gain/loss waterfall ranked by contribution, and CAGR horizontal bar with an 8% benchmark line (green ≥8%, amber 4–8%, red below).

**Holdings** — full filterable DataFrame with a dropdown to drill into any single instrument type. All 8 key columns shown: name, type, invested, current, gain ₹, gain %, CAGR %, tax class.

**Tax Summary** — pie chart by tax classification plus three KPI cards showing LTCG gains and estimated tax (12.5% above ₹1.25L, Budget 2024 rates), STCG gains and tax (20%), and total EEE assets (PPF + NPS, fully tax-free).

**Goal Tracker** — four live sliders (goal amount, years, expected return %, monthly SIP). As you drag any slider the corpus projection chart updates instantly, showing the gap to goal line and whether you're on track.

**Ask AI** — six quick-question buttons, full chat interface. If Notebook 2's agent is still in the same Kaggle session it auto-connects; otherwise the rule-based fallback covers the 6 most common query types (net worth, CAGR, tax, PPF, NPS, FD) without needing the LLM.

**Export PDF** — one button generates a multi-page PDF: dark header, four KPI boxes, allocation table with alternating row shading, full holdings detail table, and all four Plotly charts embedded as PNG images (requires `kaleido`).

**Run order on Kaggle:** 1 → 2 → 3 in the same session. If GPU memory is tight after Notebook 2, you can run Notebook 3 standalone — the dashboard works fully with the rule-based fallback, and you get the full AI agent only when Notebook 2 is warm in the same session.

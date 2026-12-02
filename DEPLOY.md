# Deploying the Thermo-Arbitrage app

Two free options. Both give you a public link you can send to anyone. Option A is the easiest.

## Before you start: put the code on GitHub

1. Unzip `thermoarb.zip`.
2. On github.com, click **New repository**. Name it, e.g., `thermo-arbitrage`. Make it **Public**, and don't add a
   README. The project already has one.
3. In a terminal, inside the unzipped `thermoarb` folder:

```bash
git init
git add .
git commit -m "Thermo-Arbitrage app"
git branch -M main
git remote add origin https://github.com/<your-username>/thermo-arbitrage.git
git push -u origin main
```

(No terminal? On the new repo page, use **uploading an existing file** and drag in every file and folder. Include
the `.streamlit` folder, which some file browsers hide.)

## Option A: Streamlit Community Cloud (recommended)

1. Go to **share.streamlit.io** and sign in with GitHub. Authorise Streamlit when GitHub asks.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `<your-username>/thermo-arbitrage`. Branch: `main`. Main file path: `app.py`.
4. Open **Advanced settings** and set **Python version to 3.12**. The default is older and may fail to install the
   current pandas.
5. Optional: pick a custom subdomain, e.g., `thermo-arbitrage.streamlit.app`.
6. Click **Deploy**. The first build takes about 2-5 minutes while it installs packages.

To use **Live real-world data**, create a free GridStatus.io key (sign up at gridstatus.io → **Settings → API**
→ create key). In the Streamlit app's **⋮ → Settings → Secrets**, paste `GRIDSTATUS_API_KEY = "your-key"` and
save. Weather, gas and stock data need no keys. With no key at all, choose **Direct from ISOs** and untick
**Include PJM** for a Texas-only run.

Every `git push` redeploys the app automatically. Free apps go to sleep after a period without visitors; the first
visitor then clicks a button to wake the app, which takes about 30 seconds.

## Option B: Hugging Face Spaces (Docker)

1. Sign up at huggingface.co → **New Space**. SDK: **Docker**, blank template, hardware: free CPU.
2. Edit the Space's `README.md` so it starts with this header (keep your own text below it):

```yaml
---
title: Thermo-Arbitrage
emoji: 🌡️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---
```

3. Upload all project files, including `Dockerfile`, through the Space's **Files** tab, or `git push` to the
   Space's git URL.
4. The Space builds from the Dockerfile and starts in a few minutes.

## Run it on your own laptop

```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

## Using the app

- **Simulated world:** pick causal, spurious or null; change the true effect, the heat confounder, geocoding errors
  and hedge-estimate noise; then press **Run analysis** (about 10-20 seconds). The **Power** tab shows how often the
  design detects an effect of a given size.
- **Live real-world data:** choose the market (US or Australia). Australia needs no key. Pick a date range of at least ~15 months and press **Run analysis**. The first
  download can take several minutes; results are cached for 6 hours. The **Prediction equation** tab shows the
  fitted equation, how well it predicted the held-out period, and tomorrow's expected move per company.
- **Upload real data:** a ZIP of CSVs in the schema shown on the app's start page and in `thermoarb/loaders.py`.
  Large 5-minute LMP files can be slow on the free tier. Start with a few nodes and one or two years.

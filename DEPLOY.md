# Deploy: page on Vercel, renders on a GPU host

```
Browser ──► Vercel (static page: index.html, sw.js, config.js)
   │
   └──────► GPU host (this repo's Docker image, https)  ◄── models downloaded once, outputs on a volume
```
The page loads from Vercel. A small service worker (`static/sw.js`) sends every `/api`, `/outputs` and `/review` request
straight from the browser to the GPU host with a login token, so uploads never pass through Vercel's size limits.

**Status: built and tested locally** (page on one port, password-protected backend on another, login, upload check, a preserve
render, images through the worker, second visit without login). **Not yet tried on Vercel or on a real GPU host.**

## 1. Run the backend on a GPU host
Any host that runs a Docker image with an NVIDIA GPU and gives you an **https** address (a page on https cannot call plain http).
Typical choices: RunPod (pod or serverless), Modal, Vast.ai, Lambda, your own server behind Caddy/nginx.

```
docker build -t facade-maker .
docker run --gpus all -p 8000:8000 \
  -e APP_PASSWORD='choose-a-long-password' \
  -e TOKEN_SECRET='another-long-random-string' \
  -e CORS_ORIGINS='https://YOUR-APP.vercel.app' \
  -e DEFAULT_ENGINE=sd15 \
  -v facade-out:/data/outputs -v facade-hf:/data/hf facade-maker
```
| Setting | Meaning |
|---|---|
| `APP_PASSWORD` | Required in production. Users see a login screen. |
| `TOKEN_SECRET` | Signs login tokens. Keep it the same across restarts and copies. Tokens last `TOKEN_DAYS` (30). |
| `CORS_ORIGINS` | The exact page address(es), comma separated, no `*`. |
| `OUTPUT_DIR` | Where renders and projects are stored (default `/data/outputs` in the image). **Mount a persistent volume here**, or everything is lost when the container stops. |
| `HF_HOME` | Model cache (`/data/hf`). Put it on a volume so models download once. |
| `MAX_UPLOAD_MB`, `RETENTION_DAYS` | Upload limit, automatic deletion of old renders. |

Check `https://YOUR-GPU-HOST/api/health` returns `{"ok": true}`. The first render downloads the models (several GB) and is slow.
Serverless GPU hosts scale to zero: the first request after idle waits for the container and the models to load (tens of seconds
to minutes). An always-on GPU avoids that but is billed while idle.

## 2. Put the page on Vercel
1. Import this repository in Vercel. `vercel.json` already sets the output folder (`static`) and writes `config.js` at build time.
2. In the project's Environment Variables add `API_BASE` = `https://YOUR-GPU-HOST` (no trailing slash).
3. Deploy. Open the Vercel address: you get the login screen, then the app.
4. Put that Vercel address into `CORS_ORIGINS` on the GPU host (step 1) and restart it.

Client review links are built on the GPU host's address, so customers open them without any password and without the page.

## Limits to know
- One GPU worker handles one render at a time (others queue). Several containers would need a shared queue and database: not built.
- Per-user accounts: set `ACCOUNTS=1` (+ `SESSION_SECRET`). People sign up with email + password and accept `/terms`; set `ALLOW_SIGNUP=0` to close sign-up, `ADMIN_EMAILS=a@b.c` for admins (unlimited, can change plans). Free 15 / Pro 300 / Studio 1500 AI images a month (`PLANS_JSON` to change). Stripe (`STRIPE_SECRET_KEY`, `STRIPE_PRICE_PRO`, `STRIPE_WEBHOOK_SECRET`, `PUBLIC_APP_URL`) is written but not tested against live Stripe.
- Job and project data live on the GPU host's volume, not in Vercel.
- Service workers need https (or localhost) and a current browser.
- Cost and speed per image are unmeasured until it runs on a real GPU.
- Before selling: see `LICENSES.md` and put the model use restrictions in your customer terms.

## Free-credit GPU host: Modal (`modal_app.py`)

Modal bills per second of GPU use and its free plan includes a monthly credit (check modal.com/pricing for the current amount). Nothing is billed while idle.

1. `pip install modal && modal setup`
2. `modal secret create facade-secrets ACCOUNTS=1 SESSION_SECRET=<long random> CORS_ORIGINS=https://<your-app>.vercel.app`
3. `modal deploy modal_app.py` → prints the backend URL.
4. Put that URL in `static/config.js` (`apiBase`) and deploy `static/` to Vercel (see above).

Notes:
- First request after idle is slow (container start + model load from the `facade-models` volume; the very first one also downloads the models).
- Default GPU is L4 (`MODAL_GPU=T4` for SD1.5 only). Idle release after 300 s (`MODAL_SCALEDOWN`).
- Kept to **one GPU container** (`MODAL_MAX_GPUS=1`) because job state lives in memory; the multi-GPU slots work inside one machine with several GPUs, not across Modal containers.
- Written and import-checked only; not deployed from the build environment, so expect to fix small things on the first deploy.

## Branding
Each user (or the single shared account when accounts are off) can set a company name, tagline, contact line, footer text, accent colour and logo in the sidebar ("Branding"). They appear on the client review page (public links use the owner's branding), on the PDF sheets and deck, and in the app header. Stored in `brand/brand.json` + `brand/logo.png` inside the user's output folder. Logos are shrunk to 600x300 and limited to 4 MB.

## Branding profiles, client-link address and branded video
- **Profiles:** in *Branding* choose **New** to keep a separate logo, name, colours and footer per client or project. The chosen profile is used for review links, PDF decks and sheets, the before/after picture and the video. A review link remembers the profile it was made with.
- **Link address:** set *Link address for client links* (https only, e.g. `https://reviews.mystudio.com`) and copied/shared links use it instead of the app address. You must point that domain at the app yourself (DNS/reverse proxy or a Vercel/Modal domain); the app does not set up the domain.
- **Video/GIF:** tick *Put my logo on the video* to stamp the logo (or name) and an accent bar on every frame.

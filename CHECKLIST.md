# Customer-ready checklist: what is built vs what is still needed

Scoring: **2** = done and tested · **1** = partly done / works but not proven or limited · **0** = not built.
"Tested" means pytest or Playwright in mock mode, or a real CPU render. Nothing below has been run on a GPU, SDXL, SAM, or the SketchUp scripts inside SketchUp.

## A. Core promise: upload a model, pick a style, get a believable render
| # | Item | Score | What we have / gap |
|---|---|---|---|
| A1 | Upload + pick style + generate | 2 | Simple flow, 16 styles + own styles; 13 image types run in mock, 3 real CPU renders |
| A2 | Layout of the model preserved | 2 | ControlNet canny/depth; Layout score 87–100 on the 3 real renders |
| A3 | Model's own colours/materials preserved | 2 | **Preserve my model exactly** mode keeps your pixels (no AI repaint, reports % unchanged); styled mode keeps colours with the colour-lock slider |
| A4 | Glass/windows look right | 1 | Prompt + negatives + glass effects; real re-check pending |
| A5 | No unwanted objects | 1 | Clean-result negatives; not guaranteed |
| A6 | Text / name plates / fine details | 2 | **Protect areas** (plate, gate) are put back automatically in every styled render; preserve mode keeps them exactly. Old note: | Preserve mode keeps them exactly; in styled mode the AI still drops them (Restore-from-original fixes by hand) |
| A7 | Matches a reference render | 1 | Match-reference finishing: colour ~88 %, structure ~63; arches/gate hand-fitted for one case |

## B. Quality control and control over the result
| # | Item | Score | Notes |
|---|---|---|---|
| B1 | Scores (layout, structure, colour) | 2 | Shown on each option |
| B2 | Auto-tune best of N | 1 | Built, never run on real hardware |
| B3 | Edit after render (objects, textures, sky, glass, sun, undo, compare) | 2 | Mock + UI tested |
| B4 | Exact materials / reference photos / region masks | 1 | Built; real-render quality varies |
| B5 | Repeatability (seed, recipes, saved looks) | 2 | |

## C. Speed and hardware
| # | Item | Score | Notes |
|---|---|---|---|
| C1 | Acceptable render time | 0 on CPU, unknown on GPU | CPU: 3.5–6+ min per image. Needs a GPU box |
| C2 | Time estimate shown | 2 | From measured s/step |
| C3 | GPU deployment path | 1 | Dockerfile (volume, health check), compose, Colab notebook, Vercel + GPU split (`DEPLOY.md`, tested locally): never run on a real GPU or on Vercel |
| C4 | Queue / cancel / progress | 2 | Single GPU lock; no multi-user scaling |

## D. Product basics for customers
| # | Item | Score | Notes |
|---|---|---|---|
| D1 | Easy UI, guide, mobile layout | 2 | Guided tour, simple mode, upload check, phone emulation checked; no real user test |
| D2 | Export (PNG, PDF sheet, deck, spec, client review links) | 2 | |
| D3 | Projects / history / favourites | 2 | Stored locally in browser + outputs folder |
| D4 | SketchUp hand-off | 1 | Export scripts written, never run in SketchUp |
| D5 | User accounts / per-customer data | 1 | Email+password accounts, separate data per user, sign-in/sign-up screen with terms tick-box, plan/usage chip (mock-tested; no password reset yet) |
| D6 | Billing / usage limits | 1 | Monthly AI-image limits per plan with refunds; Stripe checkout/webhook written but not tried live |
| D7 | Upload size limit | 2 | `MAX_UPLOAD_MB` |

## E. Reliability, security, legal
| # | Item | Score | Notes |
|---|---|---|---|
| E1 | Automated tests + CI | 2 | 71 pytest tests, GitHub Actions workflow; no tests on real models |
| E2 | Error messages, bad-input handling | 1 | Many guarded; no fuzz or load test |
| E3 | Security review (HTTPS, auth, rate limits) | 1 | Login screen with signed tokens, login rate limit, CORS allow-list, DEPLOY.md says to use https. Still one shared password, no external security review |
| E4 | Model licences (SD1.5 / Realistic Vision / SDXL / ControlNet) | 1 | All 13 models checked live on Hugging Face: commercial use allowed, OpenRAIL use restrictions apply (`LICENSES.md`, in-app Licences, `tools/check_licenses.py`). Still needed: customer terms of use + a lawyer's read |
| E5 | Privacy: customer images stay on your server | 1 | True by design (no cloud calls), but no retention/delete policy |
| E6 | Monitoring / backups | 0 | |
| E7 | Documentation | 2 | README, ISSUES, in-app guide |

## Overall
Items scored: 30. Points: 41 of 60 (≈ 68 %), counting C1 as 0.

- **Ready for a demo / pilot with a few architects on a GPU machine:** yes, after one real GPU run-through.
- **Ready to sell as a product:** no. Blockers: GPU hosting (C1/C3), model licence check (E4), accounts and security (D5, E3), real-hardware testing of SDXL / auto-tune / SketchUp scripts, and a trial with real customers' models.

## Suggested order
1. Run on a GPU (Colab or a rented box) and re-score A2–A6, C1, B2.
2. Check licences (E4).
3. Add accounts, rate limits, HTTPS (D5, E3).
4. Pilot with 3–5 real SketchUp models, fix what breaks.

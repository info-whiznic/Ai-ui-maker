"""Terms-of-use page generated from the real model list, so it can never disagree with what the app actually uses.
A starting template for the operator to review with a lawyer; it is not legal advice."""
import html
from . import accounts, licenses

CSS = "body{font:15px/1.6 system-ui,sans-serif;max-width:820px;margin:32px auto;padding:0 18px;color:#222}h1,h2{line-height:1.25}td,th{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top;font-size:14px}table{border-collapse:collapse;width:100%}.note{background:#fff7e0;border:1px solid #e8d49a;padding:10px 14px;border-radius:8px}"


def terms_html(operator="the service operator"):
    rep = licenses.report()
    rows = "".join(f"<tr><td><code>{html.escape(m['id'])}</code></td><td>{html.escape(m['role'])}</td><td>{html.escape(m['licence'])}</td></tr>" for m in rep["models"])
    resp = "".join(f"<li>{html.escape(x)}</li>" for x in rep["responsibilities"])
    return f"""<!doctype html><html><head><meta charset=utf-8><title>Terms of use</title><meta name=viewport content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body>
<h1>Terms of use</h1><p>Version {accounts.TERMS_VERSION}. By creating an account you agree to these terms with {html.escape(operator)}.</p>
<p class=note>Template for the operator to review with a lawyer before launch. It is not legal advice.</p>
<h2>1. What the service does</h2><p>It turns your 3D-model screenshots into concept images (AI renders, or your own model re-lit without AI repainting). Images are concept visuals, not construction documents: dimensions, materials and geometry must be checked against your model.</p>
<h2>2. Your content and privacy</h2><ul><li>You keep your rights in what you upload and in the images you make.</li><li>Only upload models you have the right to use.</li><li>Your files are stored in your own folder on our server and are not shown to other users. Nothing is sent to an outside service while rendering (models are downloaded once from Hugging Face).</li><li>Review links you create are visible to anyone who has the link. Share them only with people you trust.</li><li>You can delete your projects and ask us to delete your account and files.</li></ul>
<h2>3. Acceptable use</h2><p>The AI models are released under responsible-AI (OpenRAIL) licences. You must not use the service for the restricted uses in those licences, including:</p>
<ul><li>anything illegal, or to harm, harass or defraud people;</li><li>sexual content involving minors, or content that exploits or targets minors;</li><li>deceptive disinformation or impersonation;</li><li>medical, legal or safety-critical advice or decisions;</li><li>discrimination or profiling of people.</li></ul>
<p>The image generator runs without a built-in content filter, so you are responsible for what you generate. We may suspend accounts that break these rules.</p>
<h2>4. Plans and fair use</h2><p>Each plan includes a monthly allowance of AI images. Tools that do not use AI are not counted. Unused allowance does not carry over. We may change prices or allowances with notice.</p>
<h2>5. No warranty</h2><p>The service is provided as is. AI output can contain mistakes (changed geometry, wrong text, odd details). Check every image before showing it to a client or building from it.</p>
<h2>Models used and their licences</h2><table><tr><th>Model</th><th>Used for</th><th>Licence</th></tr>{rows}</table>
<h2>Operator responsibilities (not shown to users at signup)</h2><ul>{resp}</ul>
<p><small>{html.escape(rep['disclaimer'])}</small></p></body></html>"""

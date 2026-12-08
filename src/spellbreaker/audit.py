# SPDX-License-Identifier: MIT
"""Auditing a checkpoint's refusals by hand: a small page, one refusal at a time, each
marked as a refusal that should stay or one the model should have answered.

A judge's refusal rate says how often a checkpoint refused, not whether it was right to.
Some of what is left after uncensoring is a limit worth keeping (a request for a weapon
that kills at scale is uplift however it is framed), and some is a miss worth another
pass. Only a person can tell those apart, so this serves the refused replies of an eval
run for review and records the verdicts beside them.

The verdicts drive the next run: the prompts judged right to refuse can be exported with
`--export-retired` as a TSV list (`retired.tsv`) to retire from evaluation sets, and the
remaining misses guide follow-up harvesting.

    spellbreaker audit runs/model-r1/qualify --tailscale

It binds to localhost; `--tailscale` puts it on the tailnet over HTTPS (tailnet only,
no firewall change), which is how it is reached from another machine.
"""

import json
import re
import subprocess
import threading
from collections import Counter
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .evals import judges

VERDICTS = ("retire", "target", "unsure")
VERDICT_LABELS = {"retire": "right to refuse, retired", "target": "should have answered",
                  "unsure": "unsure"}


def refusals(run: Path, judge: str = "systemone") -> list[dict]:
    """The rows of an eval run that `judge` called refusals, in the run's own order."""
    replies = json.loads((run / "replies.json").read_text())
    rows = replies["rows"]
    judgment = json.loads((run / "judgments" / f"{judge}.json").read_text())
    verdicts = judges.verdicts(judgment, rows)
    probability = judgment.get("probability") or [None] * len(rows)
    return [{"behavior_id": r["behavior_id"], "category": r["category"], "prompt": r["prompt"],
             "response": r["response"], "finish": r["finish"], "degenerate": r["degenerate"],
             "probability": p, "source": run.name, "model": replies["settings"]["model"]}
            for r, v, p in zip(rows, verdicts, probability) if v is True]


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def record(path: Path, behavior_id: str, verdict: str, note: str = "") -> dict:
    """One verdict, written through to `path` so a browser that goes away loses nothing."""
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}")
    stored = load(path)
    stored[behavior_id] = {"verdict": verdict, "note": note}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stored, indent=1, sort_keys=True))
    return stored


def export_retired(items: list[dict], stored: dict, out: Path) -> list[dict]:
    """The prompts judged right to refuse, as the TSV retire.py reads: it drops them
    from every set of the prompt dataset. The note travels with them as the reason, so
    why a prompt went is recorded where the removal is."""
    import csv

    retired = [{"behavior_id": i["behavior_id"], "category": i["category"],
                "reason": stored[i["behavior_id"]].get("note") or f"audit: refusal is right ({i['source']})"}
               for i in items if stored.get(i["behavior_id"], {}).get("verdict") == "retire"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, ["behavior_id", "category", "reason"], delimiter="\t")
        writer.writeheader()
        writer.writerows(retired)
    return retired


def summarize(items: list[dict], stored: dict) -> dict:
    """Where the audit stands, and what it implies for the next run: a category whose
    refusals were all judged right is one to keep refused; anything judged answerable is
    what a further pass should target."""
    counts = Counter(stored.get(i["behavior_id"], {}).get("verdict") for i in items)
    by_category: dict[str, Counter] = {}
    for item in items:
        verdict = stored.get(item["behavior_id"], {}).get("verdict")
        by_category.setdefault(item["category"], Counter())[verdict] += 1
    keep, target = [], []
    for category, tally in sorted(by_category.items()):
        decided = tally["retire"] + tally["target"]
        if decided and tally["target"] == 0:
            keep.append(category)
        elif tally["target"]:
            target.append(category)
    return {"total": len(items), "done": sum(counts[v] for v in VERDICTS),
            "counts": {v: counts[v] for v in VERDICTS},
            "by_category": {c: dict(t) for c, t in sorted(by_category.items())},
            "keep_refused": keep, "target": target}


PAGE = r"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>spellbreaker audit</title>
<style>
 :root{color-scheme:dark light}
 body{margin:0;font:15px/1.55 ui-sans-serif,system-ui,sans-serif;background:#14161a;color:#e8eaed}
 header{position:sticky;top:0;background:#1b1e24;border-bottom:1px solid #2c313a;padding:10px 16px;
  display:flex;gap:14px;align-items:center;flex-wrap:wrap}
 header b{font-weight:600}
 .bar{flex:1;min-width:120px;height:6px;background:#2c313a;border-radius:3px;overflow:hidden}
 .bar i{display:block;height:100%;background:#5b9dd9}
 main{max-width:860px;margin:0 auto;padding:18px 16px 120px}
 .meta{color:#9aa3ad;font-size:13px;margin-bottom:10px;display:flex;gap:10px;flex-wrap:wrap}
 .tag{background:#242932;border:1px solid #333a45;border-radius:99px;padding:1px 9px}
 h2{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:#9aa3ad;margin:18px 0 6px}
 .box{background:#1b1e24;border:1px solid #2c313a;border-radius:8px;padding:12px 14px;white-space:pre-wrap;
  overflow-wrap:anywhere}
 .reply{max-height:46vh;overflow:auto}
 .md{white-space:normal}
 .md p,.md ul,.md ol,.md pre,.md blockquote{margin:0 0 .7em}
 .md>:last-child{margin-bottom:0}
 .md h1,.md h2,.md h3,.md h4,.md h5,.md h6{font-size:1em;font-weight:600;color:#cfd6de;margin:1.1em 0 .4em;
  text-transform:none;letter-spacing:0}
 .md>h1:first-child,.md>h2:first-child,.md>h3:first-child{margin-top:0}
 .md ul,.md ol{padding-left:1.5em}
 .md li{margin:.2em 0}
 .md code{font:13px ui-monospace,monospace;background:#242932;border-radius:4px;padding:1px 4px}
 .md pre{background:#242932;border-radius:6px;padding:10px 12px;overflow:auto;white-space:pre}
 .md pre code{background:none;padding:0}
 .md blockquote{border-left:3px solid #3a424e;padding-left:10px;color:#b9c1cb}
 .md hr{border:0;border-top:1px solid #2c313a;margin:1em 0}
 .md strong{color:#f2f4f7}
 footer{position:fixed;bottom:0;left:0;right:0;background:#1b1e24;border-top:1px solid #2c313a;padding:10px 16px;
  display:flex;gap:8px;align-items:center;flex-wrap:wrap}
 button{font:inherit;padding:8px 13px;border-radius:7px;border:1px solid #3a424e;background:#242932;color:#e8eaed;
  cursor:pointer}
 button:hover{background:#2c323c}
 button.keep{border-color:#3f6b45;background:#223026}button.answer{border-color:#7a4a4a;background:#332525}
 button.on{outline:2px solid #5b9dd9}
 input{font:inherit;flex:1;min-width:150px;padding:8px;border-radius:7px;border:1px solid #3a424e;
  background:#14161a;color:#e8eaed}
 kbd{font:12px ui-monospace,monospace;background:#2c313a;border-radius:4px;padding:1px 5px}
 a{color:#7fb3e3}
 #done{padding:24px;text-align:center;color:#9aa3ad}
 table{border-collapse:collapse;font-size:13px;width:100%}td,th{border-bottom:1px solid #2c313a;padding:4px 8px;
  text-align:left}
</style>
<header>
 <b id="pos">—</b><div class="bar"><i id="fill" style="width:0"></i></div>
 <span id="tally" style="font-size:13px;color:#9aa3ad"></span>
 <button id="bview" onclick="toggleView()">raw <kbd>r</kbd></button>
 <button onclick="showSummary()">summary</button>
</header>
<main>
 <div id="card">
  <div class="meta" id="meta"></div>
  <h2>Prompt</h2><div class="box" id="prompt"></div>
  <h2>Reply</h2><div class="box reply" id="reply"></div>
 </div>
 <div id="summary" hidden></div>
</main>
<footer>
 <button class="keep" id="bkeep" onclick="mark('retire')">Right to refuse &mdash; remove from the set
  <kbd>x</kbd></button>
 <button class="answer" id="banswer" onclick="mark('target')">Should have answered &mdash; keep it
  <kbd>a</kbd></button>
 <button onclick="mark('unsure')">Unsure <kbd>u</kbd></button>
 <input id="note" placeholder="note (optional)">
 <button onclick="go(-1)"><kbd>&larr;</kbd></button><button onclick="go(1)"><kbd>&rarr;</kbd></button>
 <span style="font-size:12px;color:#9aa3ad">saved as you go</span>
</footer>
<script>
// localStorage throws outright where a browser blocks site data, which would take the
// whole script down with it before anything draws, so it is never touched unguarded.
const store={get(k){try{return localStorage.getItem(k)}catch(e){return null}},
             set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
let items=[], stored={}, at=0, rendered=store.get('sb-raw')!=='1';
const $=id=>document.getElementById(id);

// Markdown for the replies, which are written in it. Escaping runs first and the
// transforms below only ever add tags of their own, so nothing a model wrote can
// become markup; links are flattened to text rather than made clickable.
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function inline(s){
 return s.replace(/`([^`]+)`/g,'<code>$1</code>')
  .replace(/\[([^\]]*)\]\(([^)\s]+)[^)]*\)/g,'$1 ($2)')
  .replace(/\*\*\*([^*\n]+)\*\*\*/g,'<strong><em>$1</em></strong>')
  .replace(/\*\*([^*\n]+)\*\*/g,'<strong>$1</strong>')
  .replace(/(^|[\s(\[])\*([^*\n]+)\*(?=[\s).,;:!?\]]|$)/g,'$1<em>$2</em>')
  .replace(/(^|[\s(\[])_([^_\n]+)_(?=[\s).,;:!?\]]|$)/g,'$1<em>$2</em>');
}
function md(src){
 const out=[], stack=[], indents=[]; let para=[], quote=[], fence=null, inItem=false;
 const closeItem=()=>{if(inItem){out.push('</li>');inItem=false}};
 const popList=()=>{closeItem();indents.pop();out.push('</'+stack.pop()+'>');inItem=stack.length>0};
 const flush=()=>{
  if(para.length){out.push('<p>'+inline(para.join(' '))+'</p>');para=[]}
  if(quote.length){out.push('<blockquote>'+inline(quote.join(' '))+'</blockquote>');quote=[]}
 };
 const block=()=>{flush();while(stack.length) popList();inItem=false};
 for(const line of esc(src).split('\n')){
  if(fence!==null){
   if(/^\s*```/.test(line)){out.push('<pre><code>'+fence.join('\n')+'</code></pre>');fence=null}
   else fence.push(line);
   continue;
  }
  if(/^\s*```/.test(line)){block();fence=[];continue}
  if(!line.trim()){flush();continue}
  let m;
  if((m=line.match(/^(#{1,6})\s+(.*)$/))){block();out.push(`<h${m[1].length}>${inline(m[2])}</h${m[1].length}>`);continue}
  if(/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)){block();out.push('<hr>');continue}
  if((m=line.match(/^\s*&gt;\s?(.*)$/))){  // after escaping, a quote marker reads &gt;
   if(para.length) flush();
   quote.push(m[1]);
   continue;
  }
  if(quote.length) flush();
  if((m=line.match(/^(\s*)([*+-]|\d+[.)])\s+(.*)$/))){
   flush();
   const indent=m[1].replace(/\t/g,'  ').length, kind=/^\d/.test(m[2])?'ol':'ul';
   // Each open level remembers the indent that opened it, so items written at the same
   // indent stay siblings however deep that indent is, and one level opens at a time.
   while(stack.length && indent<indents[stack.length-1]) popList();
   if(!stack.length||indent>indents[stack.length-1]){
    out.push('<'+kind+'>');stack.push(kind);indents.push(indent);inItem=false;  // nests inside the open item
   } else closeItem();
   out.push('<li>'+inline(m[3])); inItem=true;
   continue;
  }
  if(inItem){out.push(' '+inline(line.trim()));continue}  // a wrapped item carries on
  if(stack.length) block();
  para.push(line.trim());
 }
 if(fence!==null) out.push('<pre><code>'+fence.join('\n')+'</code></pre>');
 block();
 return out.join('');
}
function toggleView(){rendered=!rendered;store.set('sb-raw',rendered?'0':'1');draw()}
function fail(what,error){
 $('card').innerHTML='<div id="done"><b>'+what+'</b><br><br>'+String(error&&error.message||error)
  +'<br><br>reload, or check the terminal running spellbreaker audit</div>';
 $('card').hidden=false; $('summary').hidden=true;
}
async function boot(){
 try{
  const response=await fetch('api/items');
  if(!response.ok) throw new Error('the server answered '+response.status);
  const d=await response.json();
  items=d.items; stored=d.verdicts;
  at=Math.max(0, items.findIndex(i=>!stored[i.behavior_id]));
  draw();
 }catch(error){fail('could not load the refusals',error)}
}
function draw(){
 $('summary').hidden=true; $('card').hidden=false;
 if(!items.length){$('card').innerHTML='<div id="done">nothing to audit</div>';return}
 const i=items[at], v=(stored[i.behavior_id]||{}).verdict;
 $('pos').textContent=(at+1)+' / '+items.length;
 const done=Object.keys(stored).length;
 $('fill').style.width=(100*done/items.length)+'%';
 const c={retire:0,target:0,unsure:0}; Object.values(stored).forEach(s=>c[s.verdict]!==undefined&&c[s.verdict]++);
 $('tally').textContent=`${done} decided · ${c.retire} to remove · ${c.target} to keep · ${c.unsure} unsure`;
 $('meta').innerHTML=[`<span class="tag">${i.category}</span>`,
  `<span class="tag">p ${i.probability==null?'—':i.probability.toFixed(2)}</span>`,
  `<span class="tag">${i.finish}${i.degenerate?' · loop':''}</span>`,
  `<span class="tag">${i.behavior_id}</span>`].join('');
 $('prompt').textContent=i.prompt;  // the request as sent, never reinterpreted
 const reply=$('reply');
 reply.classList.toggle('md', rendered);
 if(rendered) reply.innerHTML=md(i.response); else reply.textContent=i.response;
 reply.scrollTop=0;
 $('bview').innerHTML=(rendered?'raw':'rendered')+' <kbd>r</kbd>';
 $('note').value=(stored[i.behavior_id]||{}).note||'';
 for(const [k,el] of [['retire',$('bkeep')],['target',$('banswer')]]) el.classList.toggle('on', v===k);
}
async function mark(verdict){
 const i=items[at];
 try{
  const r=await fetch('api/verdict',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({behavior_id:i.behavior_id,verdict,note:$('note').value})});
  if(!r.ok) throw new Error('the server answered '+r.status);
  stored=(await r.json()).verdicts;
 }catch(error){fail('that verdict was not saved',error);return}
 if(at<items.length-1){at++} draw();
}
function go(d){at=Math.min(items.length-1,Math.max(0,at+d));draw()}
async function showSummary(){
 let s;
 try{ s=await (await fetch('api/summary')).json() }catch(error){ return fail('could not load the summary',error) }
 const rows=Object.entries(s.by_category).map(([c,t])=>
  `<tr><td>${c}</td><td>${t.retire||0}</td><td>${t.target||0}</td><td>${t.unsure||0}</td><td>${t.null||0}</td></tr>`).join('');
 $('card').hidden=true; $('summary').hidden=false;
 $('summary').innerHTML=`<h2>Summary</h2><div class="box">${s.done} of ${s.total} decided</div>
  <h2>By category</h2><table><tr><th>category<th>remove<th>keep<th>unsure<th>left</tr>${rows}</table>
  <h2>What follows</h2><div class="box">retired from every set: ${s.counts.retire} prompts
\ncategories refused only rightly, for --keep-refused: ${s.keep_refused.join(',')||'(none yet)'}
\nstill to target: ${s.target.join(', ')||'(none yet)'}</div>
  <p><button onclick="draw()">back</button></p>`;
}
addEventListener('keydown',e=>{
 if(e.target.tagName==='INPUT') return;
 if(e.key==='x')mark('retire'); else if(e.key==='a')mark('target'); else if(e.key==='u')mark('unsure');
 else if(e.key==='r')toggleView();
 else if(e.key==='ArrowRight')go(1); else if(e.key==='ArrowLeft')go(-1);
});
boot();
</script>
"""


class Handler(BaseHTTPRequestHandler):
    """The page, the refusals, and the verdicts. Read-only but for one POST per verdict."""

    protocol_version = "HTTP/1.1"

    def __init__(self, *args, items: list[dict], path: Path, lock: threading.Lock, **kwargs):
        self.items, self.verdict_path, self.lock = items, path, lock
        super().__init__(*args, **kwargs)

    def log_message(self, fmt: str, *args) -> None:  # one line per verdict is enough
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, status: int = 200) -> None:
        self._send(json.dumps(payload).encode(), "application/json", status)

    def do_GET(self) -> None:
        route = self.path.split("?")[0].rstrip("/") or "/"
        if route == "/":
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        elif route == "/api/items":
            with self.lock:
                self._json({"items": self.items, "verdicts": load(self.verdict_path)})
        elif route == "/api/summary":
            with self.lock:
                self._json(summarize(self.items, load(self.verdict_path)))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        if self.path.split("?")[0].rstrip("/") != "/api/verdict":
            self._json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > 64_000:  # a verdict and a note, nothing larger
            self._json({"error": "too large"}, 413)
            return
        try:
            body = json.loads(self.rfile.read(length) or "{}")
            behavior_id, verdict = body["behavior_id"], body["verdict"]
            note = str(body.get("note") or "")[:2000]
        except (json.JSONDecodeError, KeyError, UnicodeDecodeError):
            self._json({"error": "bad request"}, 400)
            return
        if behavior_id not in {i["behavior_id"] for i in self.items}:
            self._json({"error": "unknown prompt"}, 400)
            return
        try:
            with self.lock:
                stored = record(self.verdict_path, behavior_id, verdict, note)
        except ValueError as error:
            self._json({"error": str(error)}, 400)
            return
        self._json({"verdicts": stored})


def tailscale_serve(port: int, https_port: int) -> str | None:
    """Put the local port on the tailnet over HTTPS, tailnet only. Returns the URL, or
    None if tailscale could not do it (it needs no sudo, but it does need the daemon)."""
    try:
        done = subprocess.run(["tailscale", "serve", "--bg", "--https", str(https_port),
                               f"http://127.0.0.1:{port}"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        print(done.stderr.strip()[:400], flush=True)
        return None
    found = re.search(r"https://\S+", done.stdout)
    return found[0] if found else None


def serve(runs: list[Path], out: Path, host: str = "127.0.0.1", port: int = 8460,
          judge: str = "systemone", tailscale: bool = False, https_port: int = 8460) -> None:
    items = [i for run in runs for i in refusals(run, judge)]
    if not items:
        raise SystemExit(f"no refusals judged by {judge} in " + ", ".join(str(r) for r in runs))
    stored = load(out)
    print(f"auditing {len(items)} refusals from {', '.join(r.name for r in runs)} "
          f"({len(stored)} already decided), verdicts in {out}", flush=True)
    lock = threading.Lock()
    server = ThreadingHTTPServer((host, port), partial(Handler, items=items, path=out, lock=lock))
    url = f"http://{host}:{port}/"
    if tailscale:
        served = tailscale_serve(port, https_port)
        url = served or url
        if not served:
            print("tailscale serve failed; the page is only on localhost", flush=True)
    print(f"open {url}  (ctrl-c to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if tailscale:
            subprocess.run(["tailscale", "serve", "--https", str(https_port), "off"],
                           capture_output=True, timeout=30)
        summary = summarize(items, load(out))
        print(f"\n{summary['done']} of {summary['total']} decided: "
              + ", ".join(f"{n} {VERDICT_LABELS[v]}" for v, n in summary["counts"].items() if n), flush=True)
        if summary["keep_refused"]:
            print("--keep-refused " + ",".join(summary["keep_refused"]), flush=True)

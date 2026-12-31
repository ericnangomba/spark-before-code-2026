"""Build-time only: embed fixed archive text using a pinned EmbeddingGemma 2 ONNX export.
No personal data or prompts are sent to a server; the model files are local.
"""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_REPO = "surus-ai/embeddinggemma-2-onnx"
MODEL_REVISION = "ebaf47a27f242c9afc7d8647c68a544742dce04d"
EXPECTED = {
    "model_q8.onnx": "c8f538ceb8fc17d789367891fe2436f5f6309830d908f3177dc915c979ba2b99",
    "tokenizer.json": "22c064aaa468855d6211fe5c2ec8fdec595c97c55eb2ffd3b9fdf71a93b16292"
}
PREFIX = "task: sentence similarity | query: "
DIMS = 256
LENSES = [
    {"label":"Trust and proof", "query":"Make sure a confident interface or statement is supported by verified evidence, and keep the proof visible."},
    {"label":"Human control", "query":"Give people control over consent, privacy, personal information and who can access or share their records."},
    {"label":"Prevent costly mistakes", "query":"Check requirements and constraints early to prevent wasted time, money, resources and avoidable errors."},
    {"label":"Works in everyday life", "query":"Adapt to existing phones, routines, limited connectivity, affordability and practical real-world workflows."},
    {"label":"Build for repeat value", "query":"Create a dependable habit or repeat workflow beyond a one-off demonstration, keep information useful and current."},
]

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True,type=Path)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    for name,expected in EXPECTED.items():
        assert sha(args.model_dir/name)==expected, f"Unexpected model asset {name}"
    html=args.archive.read_text()
    cs=json.loads(re.search(r'<script id="case-data" type="application/json">([\s\S]*?)</script>',html)[1])
    tok=Tokenizer.from_file(str(args.model_dir/'tokenizer.json'))
    opt=ort.SessionOptions();opt.intra_op_num_threads=2
    session=ort.InferenceSession(str(args.model_dir/'model_q8.onnx'),sess_options=opt,providers=["CPUExecutionProvider"])
    def embed(sentence):
        enc=tok.encode(PREFIX+sentence)
        ids=np.array([enc.ids],dtype=np.int64);mask=np.array([enc.attention_mask],dtype=np.int64)
        hidden=session.run(["last_hidden_state"],{"input_ids":ids,"attention_mask":mask})[0]
        m=mask[:,:,None].astype(np.float32)
        pooled=((hidden*m).sum(axis=1)/m.sum(axis=1))[0][:DIMS]
        norm=np.linalg.norm(pooled)
        assert np.isfinite(norm) and norm>0
        return np.rint(pooled/norm*10000).astype(int).tolist()
    result={"model":"Google EmbeddingGemma 2", "export":MODEL_REPO,"revision":MODEL_REVISION,"dimensions":DIMS,"scale":10000,"assets":EXPECTED,"lenses":[],"cases":{}}
    for lens in LENSES:
        result["lenses"].append({**lens,"vector":embed(lens["query"])})
    for c in cs:
        result["cases"][c["id"]]={"overview":embed(c["scenario"]+" "+c["lesson"]),"decisions":[embed(label+" "+consequence) for label,consequence in c["options"]]}
    args.output.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n')
    for l in result["lenses"]:
        v=np.array(l["vector"])
        def score(a):
            a=np.array(a);return float(v@a/(np.linalg.norm(v)*np.linalg.norm(a)))
        rows=sorted(((score(x["overview"]),k) for k,x in result["cases"].items()),reverse=True)
        print(l["label"],[(name,round(s,3)) for s,name in rows])
    print("Embedded",len(cs)*4+len(LENSES),"fixed texts;",args.output.stat().st_size,"bytes")
if __name__=="__main__": main()

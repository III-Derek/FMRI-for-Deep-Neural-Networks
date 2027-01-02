"""Assemble a portable HTML file using the Python standard library."""
import json
from pathlib import Path

root = Path(__file__).parent


def read(file):
    return (root/file).read_text(encoding="utf8")


runtime = "\n".join(read(x+".js") for x in ["engine", "checkpoint", "cnn", "attention", "normalization"])
code = runtime + "\n" + "\n".join(read(x+".js") for x in ["spatial", "kernels", "attention-view", "normalization-view"])
code += "\nconst examples=" + read("models.json").replace("<","\\u003c") + ";\n"
for file in ["attention-example.json", "normalization-example.json"]:
    code += "examples.push(tensorModel(" + read(file).replace("<","\\u003c") + "));\n"
worker = "\n".join(read(x+".js") for x in ["engine", "cnn", "attention", "normalization"]) +'''
onmessage=({data})=>{
  try{
    const trace=inferCNN(data.graph,data.input)
    postMessage({trace},trace.map(x=>x.buffer))
  }catch(e){postMessage({error:e.message})}
}
'''
code += read("categories.js")+"\nconst workerCode="+json.dumps(worker)+";\n"
code += read("viewer.js")+"\n"+read("import.js")+"\nstartViewer();\n"
(root/"index.html").write_text(read("viewer.html").replace("<!--SCRIPTS-->", "<script>\n"+code+"\n</script>"), encoding="utf8")

"""Assemble a portable HTML file using the Python standard library."""
import json
from pathlib import Path

root = Path(__file__).parent


def read(file):
    return (root/file).read_text(encoding="utf8")


code = "\n".join(read(x+".js") for x in ["engine","checkpoint","cnn","spatial","kernels"])
code += "\nconst examples=" + read("models.json").replace("<","\\u003c") + ";\n"
worker = read("engine.js")+"\n"+read("cnn.js")+'''
onmessage=({data})=>{
  try{
    const trace=inferCNN(data.graph,data.input)
    postMessage({trace},trace.map(x=>x.buffer))
  }catch(e){postMessage({error:e.message})}
}
'''
code += read("categories.js")+"\nconst workerCode="+json.dumps(worker)+";\n"
code += read("viewer.js")+"\n"+read("import.js")
(root/"index.html").write_text(read("viewer.html").replace("<!--SCRIPTS-->", "<script>\n"+code+"\n</script>"), encoding="utf8")

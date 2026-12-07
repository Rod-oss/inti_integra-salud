"""Genera docs/arquitectura_final.png (requiere Graphviz)."""
import os
from graphviz import Digraph

AQUI = os.path.dirname(os.path.abspath(__file__))
g = Digraph("arquitectura", format="png")
g.attr(rankdir="LR", bgcolor="white", fontname="Helvetica", dpi="200", nodesep="0.35", ranksep="0.45", compound="true")
g.attr("node", shape="box", style="rounded,filled", fontname="Helvetica", fontsize="10", color="#5E7D6A", fillcolor="#F3F6F2")
g.attr("edge", fontname="Helvetica", fontsize="9", color="#555555")

g.node("usuario", "Paciente o familiar\n(navegador)", fillcolor="#FFFFFF")
g.node("github", "GitHub\ncódigo, modelos y pruebas", fillcolor="#FFFFFF", shape="folder")
with g.subgraph(name="cluster_cloud") as c:
    c.attr(label="Streamlit Community Cloud (un contenedor)", style="rounded,dashed", color="#5E7D6A", fontsize="11")
    c.node("ui", "Interfaz Streamlit\nchat, adjuntar foto, aclaraciones,\ntraza de decisión, objetivo, monitoreo")
    with c.subgraph(name="cluster_api") as a:
        a.attr(label="API REST Flask (hilo local 127.0.0.1)", style="rounded", color="#C0703F", fontsize="10")
        a.node("endpoints", "/agente/turno  /clasificar-texto\n/clasificar-imagen  /health  /metricas\nvalidación, límites, errores JSON", fillcolor="#FBF1EA", color="#C0703F")
        with a.subgraph(name="cluster_agente") as ag:
            ag.attr(label="Agente híbrido: percibir, decidir, actuar", style="rounded,filled", fillcolor="#FAFAF7", color="#2E5E4E", fontsize="10")
            ag.node("reactiva", "Capa reactiva\nvalidación de entrada\nemergencia, encuadre clínico,\ncontención (reglas)", fillcolor="#E8EFE9")
            ag.node("nlp", "NLP\nclasificador de 8 intenciones\n(TF-IDF + SVM)\n+ detector de dominio\n+ regla de vocabulario", fillcolor="#FBF1EA", color="#C0703F")
            ag.node("vision", "Visión\ncontrol de calidad\nEfficientNet-B0 (ONNX)\n2 vistas, umbral 0.60", fillcolor="#FBF1EA", color="#C0703F")
            ag.node("deliberativa", "Capa deliberativa\nmemoria de sesión, objetivo\n(cita + identificación),\naclaración, desempate por entidades,\nsiguiente paso", fillcolor="#FBF1EA", color="#C0703F")
            ag.node("herramientas", "Herramientas\nbase de conocimiento\nagenda simulada\nderivación a persona", fillcolor="#E8EFE9")
        a.node("monitor", "Monitoreo\nJSONL sin texto del paciente\nlatencia, errores, acciones", fillcolor="#E8EFE9")
g.node("colab", "Alternativa opcional:\nAPI Flask en Google Colab\n+ Cloudflare Tunnel\n(secreto API_URL)", fillcolor="#FFFFFF", style="rounded,dashed")

g.edge("usuario", "ui", label="HTTPS")
g.edge("github", "ui", label="despliegue\nautomático", style="dashed")
g.edge("ui", "endpoints", label="JSON / multipart")
g.edge("endpoints", "reactiva")
g.edge("reactiva", "nlp", label="texto sin alerta")
g.edge("reactiva", "vision", label="imagen sin alerta")
g.edge("nlp", "deliberativa", label="decisión + evidencia")
g.edge("vision", "deliberativa", label="clase + confianza")
g.edge("reactiva", "deliberativa", label="alerta: respuesta\ninmediata", style="dashed")
g.edge("deliberativa", "herramientas")
g.edge("herramientas", "endpoints", label="respuesta + traza\n+ objetivo")
g.edge("endpoints", "monitor")
g.edge("colab", "ui", label="opcional", style="dashed")
g.render(os.path.join(AQUI, "..", "arquitectura_final"), cleanup=True)
print("ok")

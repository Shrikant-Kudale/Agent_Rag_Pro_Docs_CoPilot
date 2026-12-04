"""German -> English technical glossary for cross-lingual retrieval over an English corpus (query-side translation; no external service).
Compound nouns are decomposed with a greedy longest-match over known stems."""
import re
GLOSSARY = {
 "lernen":"learning","maschinelles":"machine","maschinelle":"machine","tiefes":"deep","neuronale":"neural","neuronales":"neural","netz":"network","netze":"networks","netzwerk":"network",
 "verstärkendes":"reinforcement","verstärkungslernen":"reinforcement learning","belohnung":"reward","strategie":"policy","umgebung":"environment","aktion":"action","zustand":"state",
 "sprachmodell":"language model","sprachmodelle":"language models","grosses":"large","großes":"large","feinabstimmung":"fine-tuning","feinabstimmen":"fine-tune","training":"training","trainieren":"train",
 "datensatz":"dataset","datensätze":"datasets","tokenisierer":"tokenizer","tokenisierung":"tokenization","einbettung":"embedding","einbettungen":"embeddings","aufmerksamkeit":"attention",
 "verlustfunktion":"loss function","gradientenabstieg":"gradient descent","überanpassung":"overfitting","unteranpassung":"underfitting","klassifikation":"classification","regression":"regression",
 "entscheidungsbaum":"decision tree","zufallswald":"random forest","kreuzvalidierung":"cross-validation","merkmale":"features","merkmal":"feature","modell":"model","modelle":"models",
 "bereitstellung":"deployment","quantisierung":"quantization","speicher":"memory","grafikkarte":"gpu","verteiltes":"distributed","stapelgröße":"batch size","lernrate":"learning rate",
 "bilderzeugung":"image generation","diffusionsmodell":"diffusion model","textgenerierung":"text generation","abrufgestützte":"retrieval-augmented","abruf":"retrieval","suche":"search",
 "wie":"how","was":"what","warum":"why","funktioniert":"works","verwende":"use","verwenden":"use","laden":"load","speichern":"save","hochladen":"upload","fehler":"error","anleitung":"tutorial",
 "schnittstelle":"api","rückgabe":"return","parameter":"parameter","konfiguration":"configuration","unterschied":"difference","zwischen":"between","benutzerdefiniert":"custom",
 "ausführen":"run","beschleunigen":"speed up","vorhersage":"prediction","vorhersagen":"predict","bewerten":"evaluate","bewertung":"evaluation","metriken":"metrics","genauigkeit":"accuracy",
}
DE_STOP = frozenset("der die das den dem des ein eine einen einem einer und oder mit von vom für fuer zu zum zur im in am an auf aus bei ist sind wird werden kann können ich mein meine mich wir man es sich nicht auch als wenn dann oder nach über ueber um gibt gibt's".split())
_SUFFIX = ("", "e", "en", "n", "s", "es", "er")
_STEMS = sorted((k for k in GLOSSARY if len(k) >= 5), key=len, reverse=True)
_DE_HINT = re.compile(r"[äöüß]|\b(wie|was|warum|ich|ein|eine|der|die|das|und|mit|von|für|zum|zur|nicht|kann|wird|werden)\b", re.I)

def looks_german(q):
    ql = q.lower()
    return bool(_DE_HINT.search(ql)) or any(t in GLOSSARY and GLOSSARY[t] != t for t in re.findall(r"[\wäöüß-]+", ql))

def translate_query(q):
    out = []
    for tok in re.findall(r"[\wäöüÄÖÜß-]+", q.lower()):
        if tok in GLOSSARY: out.append(GLOSSARY[tok]); continue
        if tok in DE_STOP: continue
        parts, rest = [], tok
        while rest:
            for s in _STEMS:
                if rest.startswith(s): parts.append(GLOSSARY[s]); rest = rest[len(s):]; break
            else: break
        out.append(" ".join(parts) if parts and rest in _SUFFIX else tok)   # keep unknown tokens (model names, code identifiers are language-neutral)
    return " ".join(out)

"""Core logic: PDF -> chunks -> embeddings -> FAISS -> agents."""
import json, re, random, os
from datetime import date, timedelta
import numpy as np
import faiss, torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate


class LLM:
    """Open-source Hugging Face chat model."""
    def __init__(self, name=None):
        name = name or ("Qwen/Qwen2.5-0.5B-Instruct" if os.getenv("STUDY_ASSISTANT_QUICK") == "1" else "Qwen/Qwen2.5-1.5B-Instruct")
        self.tok = AutoTokenizer.from_pretrained(name)
        gpu = torch.cuda.is_available()
        self.model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=torch.float16 if gpu else torch.float32
        ).to("cuda" if gpu else "cpu")

    def __call__(self, prompt, max_new_tokens=400):
        messages = [{"role": "system", "content": "You are a careful study tutor. Use only the given material."},
                    {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.1, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def ask_llm(llm, template, max_new_tokens=400, **values):
    return llm(PromptTemplate.from_template(template).format(**values), max_new_tokens)


def parse_json(text):
    """Small models add extra words around JSON, so cut out the {...} part."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(match.group()) if match else None
    except json.JSONDecodeError:
        return None


class KnowledgeBase:
    """RAG retrieval: PDF text, chunking, embeddings, FAISS."""
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.embedder = SentenceTransformer(model_name)
        self.chunks, self.sources, self.index = [], [], None

    def load(self, files):
        """files: list of paths or uploaded file objects."""
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
        self.chunks, self.sources, self.index = [], [], None
        for f in files:
            name = getattr(f, "name", str(f))
            for page_no, page in enumerate(PdfReader(f).pages, 1):
                for chunk in splitter.split_text(page.extract_text() or ""):
                    self.chunks.append(chunk)
                    self.sources.append(f"{name}, page {page_no}")
        if not self.chunks:
            raise ValueError("No text found. Scanned (image-only) PDFs are not supported.")
        vectors = self.embedder.encode(self.chunks, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vectors.shape[1])   # inner product = cosine similarity
        self.index.add(np.asarray(vectors, dtype="float32"))
        return len(self.chunks)

    def search(self, query, k=4):
        q = self.embedder.encode([query], normalize_embeddings=True)
        _, ids = self.index.search(np.asarray(q, dtype="float32"), min(k, len(self.chunks)))
        return [(self.chunks[i], self.sources[i]) for i in ids[0]]

    def sample(self, n):
        """n chunks spread evenly across the whole document."""
        ids = np.linspace(0, len(self.chunks) - 1, min(n, len(self.chunks))).astype(int)
        return [self.chunks[i] for i in ids]


class SummarizerAgent:
    def __init__(self, llm, kb):
        self.llm, self.kb = llm, kb

    def run(self, detail="short", max_parts=12):
        # Map: summarise sections. Reduce: merge them.
        parts = self.kb.sample(max_parts)
        groups = ["\n".join(parts[i:i + 3]) for i in range(0, len(parts), 3)]
        notes = [ask_llm(self.llm, "List the key ideas and definitions in this text as bullets:\n{t}", 250, t=g)
                 for g in groups]
        style = "about 150 words" if detail == "short" else "about 400 words"
        return ask_llm(self.llm, "Using these notes, write a summary of {style}. Then list 'Key definitions' "
                       "and 'Important exam topics'.\n\nNotes:\n{notes}", 700,
                       style=style, notes="\n".join(notes))


class QuizAgent:
    FORMATS = {
        "mcq": '{{"topic": "...", "question": "...", "options": ["...", "...", "...", "..."], "answer": "exact text of the correct option", "explanation": "..."}}',
        "true_false": '{{"topic": "...", "question": "a statement", "options": ["True", "False"], "answer": "True or False", "explanation": "..."}}',
        "short": '{{"topic": "...", "question": "...", "answer": "model answer", "explanation": "..."}}',
    }

    def __init__(self, llm, kb):
        self.llm, self.kb = llm, kb

    def run(self, qtype="mcq", n=5, difficulty="medium", topic=""):
        if topic:
            pool = [c for c, _ in self.kb.search(topic, n)]
        else:
            pool = self.kb.sample(n * 2)
            random.shuffle(pool)
        quiz = []
        for i in range(n * 2):                       # allow retries for bad output
            if len(quiz) == n:
                break
            prompt = ("Write ONE {d} {kind} question from the material. 'topic' is 2-4 words.\n"
                      "Reply with JSON only, shaped like:\n" + self.FORMATS[qtype] +
                      "\n\nMaterial:\n{m}")
            q = parse_json(ask_llm(self.llm, prompt, 350, d=difficulty,
                                   kind=qtype.replace("_", "/"), m=pool[i % len(pool)]))
            if not q or not all(q.get(k) for k in ("question", "answer")):
                continue
            q["answer"] = str(q["answer"])
            if qtype == "true_false":
                q["options"] = ["True", "False"]
            if qtype != "short" and (not isinstance(q.get("options"), list) or q["answer"] not in q["options"]):
                continue
            if any(q["question"] == old["question"] for old in quiz):
                continue
            q.update(type=qtype, topic=str(q.get("topic") or "General"))
            quiz.append(q)
        return quiz


class EvaluatorAgent:
    def __init__(self, llm, kb):
        self.llm, self.kb = llm, kb
        self.history = []                            # (topic, fraction scored)

    def run(self, q, student_answer):
        if not student_answer or not student_answer.strip():
            score, out_of, feedback = 0, 1 if q["type"] != "short" else 5, "No answer given."
        elif q["type"] != "short":                   # objective: exact check, no LLM needed
            score, out_of = int(student_answer.strip().lower() == q["answer"].strip().lower()), 1
            feedback = "Correct." if score else f"Incorrect. Correct answer: {q['answer']}."
        else:
            context = "\n".join(c for c, _ in self.kb.search(q["question"], 3))
            reply = ask_llm(self.llm,
                "Grade the student's answer out of 5 (correctness 3, completeness 2).\n"
                "Material:\n{c}\n\nQuestion: {q}\nModel answer: {a}\nStudent answer: {s}\n\n"
                'Reply with JSON only: {{"score": 0, "feedback": "what is right, what is missing, what to revise"}}',
                300, c=context, q=q["question"], a=q["answer"], s=student_answer)
            data = parse_json(reply)
            try:
                score = max(0.0, min(5.0, float(data["score"])))
                feedback = str(data.get("feedback", ""))
            except (TypeError, KeyError, ValueError):
                return {"score": None, "out_of": 5,
                        "feedback": "Could not grade automatically. Compare with: " + q["answer"]}
            out_of = 5
        self.history.append((q["topic"], score / out_of))
        return {"score": score, "out_of": out_of, "feedback": f"{feedback} {q.get('explanation', '')}"}

    def weak_topics(self, threshold=0.6):
        scores = {}
        for topic, s in self.history:
            scores.setdefault(topic, []).append(s)
        return [t for t, v in scores.items() if sum(v) / len(v) < threshold]


class PlannerAgent:
    def __init__(self, llm, evaluator):
        self.llm, self.evaluator = llm, evaluator

    def run(self, topics, exam_date, hours_per_day=2.0, start=None):
        start = start or date.today()
        days = (exam_date - start).days
        if days < 1:
            raise ValueError("Exam date must be in the future.")
        weak = self.evaluator.weak_topics()
        queue = []
        for t in dict.fromkeys(weak + topics):       # weak topics first
            queue += [t] * (2 if t in weak else 1)   # and twice as often
        if not queue:
            raise ValueError("Enter at least one topic.")
        plan = []
        per_day = max(1, -(-len(queue) // max(1, days - 1)))
        for d in range(days):
            if d == days - 1 and days > 1:
                task = "Full revision and self-test"
            else:
                picked = [queue[(d * per_day + i) % len(queue)] for i in range(per_day)]
                task = ", ".join(dict.fromkeys(picked))
            plan.append({"Day": d + 1, "Date": str(start + timedelta(d)), "Study": task, "Hours": hours_per_day})
        return plan, weak


class CoordinatorAgent:
    """Understands the request and sends it to the right agent."""
    def __init__(self, llm=None, kb=None):
        self.llm = llm or LLM()
        self.kb = kb or KnowledgeBase()
        self.summarizer = SummarizerAgent(self.llm, self.kb)
        self.quiz = QuizAgent(self.llm, self.kb)
        self.evaluator = EvaluatorAgent(self.llm, self.kb)
        self.planner = PlannerAgent(self.llm, self.evaluator)

    def route(self, request):
        rules = {"summarize": r"summar|overview|key points",
                 "quiz": r"quiz|mcq|true.?false|test me|questions? (on|about|from)",
                 "evaluate": r"evaluat|check my|grade|mark my",
                 "plan": r"plan\b|planner|schedule|timetable"}
        for task, pattern in rules.items():
            if re.search(r"\b(?:" + pattern + ")", request.lower()):
                return task
        return "ask"

    def answer(self, question):
        hits = self.kb.search(question)
        context = "\n\n".join(c for c, _ in hits)
        reply = ask_llm(self.llm, "Answer using only the material. If it is not there, say "
                        "'Not found in your notes.'\n\nMaterial:\n{c}\n\nQuestion: {q}",
                        400, c=context, q=question)
        return reply, sorted({s for _, s in hits})

    def handle(self, request):
        task = self.route(request)
        if task in ("summarize", "quiz", "ask") and self.kb.index is None:
            return task, "Upload a PDF first."
        if task == "summarize":
            return task, self.summarizer.run()
        if task == "quiz":
            return task, self.quiz.run(n=3)
        if task == "ask":
            return task, self.answer(request)
        return task, "Use the quiz or planner section to give the details needed."
#!/usr/bin/env python3
"""Navigation agent for the Go2. It drives the dog through the console's tools.

Two entry points set the model: ask_qwen.sh loads Qwen on this GPU, ask_gpt.sh calls OpenAI.
GPT uses native function calls. Qwen writes <tool_call>{"name": ..., "arguments": {...}}</tool_call>.
Each turn runs one tool; the text and photos come back until the model calls finish.

  ./run.sh "find the red cup"          one task, then exit
  ./run.sh                             interactive: type tasks, /reset clears memory, /quit exits
Every run is logged under runs/<timestamp>/ (transcript.jsonl and the photos the model saw).
"""
import argparse
import copy
import json
import os
import re
import sys
import time

import go2_tools as tools

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

TOOLS_BLOCK = """

# Tools

You may call one function to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{specs}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
Write one or two short sentences first (what you see, why this tool), then exactly one <tool_call>."""


def openai_tools():
    """Chat Completions tool list. The console tools are the functions the model may call."""
    return [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}}
            for t in tools.TOOLS]


def system_prompt(native_tools=False, path=None):
    with open(path or os.path.join(HERE, "prompt.md")) as f:
        base = f.read().strip()
    if os.environ.get("GO2_BASELINE") == "1":
        base = BASELINE + "\n\n" + base
    if native_tools:
        return base + "\n\nThe tools are available as functions. Call exactly one each turn."
    specs = "\n".join(json.dumps(t) for t in openai_tools())
    return base + TOOLS_BLOCK.format(specs=specs)


BASELINE = """This is the baseline search. The only scene file is the initial scene. Ignore any glasses update.
You have 3 trials, meaning 3 desks.
Trial 1: where_is for the object. That is the desk in the initial scene. Then take_photo and compare it with the reference photo.
If the live picture does not show that same object, trial 2 and trial 3 are each go_to to one other of desk_khang, desk_oliver, desk_kang, desk_joseph that you have not scanned yet, then scan once.
After 3 desks, finish. found=true only when the live picture matches the reference."""


CARRIERS = ("desk_khang", "desk_oliver", "desk_kang", "desk_joseph")


def trial_decision(visited, limit, dest):
    """Return (visited, refusal). refusal is None when the tool may run."""
    if dest is None:
        return list(visited), None
    if dest == "coordinates":
        return list(visited), ("refused: this baseline drives only to a desk id. "
                               "Trial 1 is where_is. Later trials are go_to(place=<one other desk>).")
    if dest == "unknown":
        return list(visited), "refused: that object is not in the initial scene."
    if dest not in CARRIERS:
        return list(visited), (f"refused: {dest} is not one of the four desks "
                               f"({', '.join(CARRIERS)}).")
    visited = list(visited)
    if dest in visited:
        return visited, None
    if len(visited) >= limit:
        return visited, (f"refused: {limit} trials already used ({', '.join(visited)}). "
                         "Call finish with what you saw.")
    visited.append(dest)
    return visited, None


def _first_json(s):
    """The first balanced {...} object in s, or None."""
    start = s.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start:i + 1]), start
                    except ValueError:
                        break
        start = s.find("{", start + 1)
    return None, -1


def parse_reply(reply):
    """(thought, name, arguments). name is None when the model did not call a tool."""
    m = TOOL_RE.search(reply)
    if m:
        thought = reply[:m.start()].strip()
        try:
            obj = json.loads(m.group(1))
        except ValueError:
            obj, _ = _first_json(m.group(1))
    else:
        obj, pos = _first_json(reply)
        if not (isinstance(obj, dict) and "name" in obj):
            return reply.strip(), None, None
        thought = re.sub(r"```(?:json)?\s*$", "", reply[:pos].strip()).strip()
    if not isinstance(obj, dict) or "name" not in obj:
        return reply.strip(), None, None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    return thought, str(obj["name"]), args if isinstance(args, dict) else {}


def prune_images(messages, keep):
    """A copy of messages with all but the last `keep` images replaced by a short text, so the context
    stays within the model's limit. The model's own log tells it what those photos showed."""
    out = copy.copy(messages)
    seen = 0
    for i in range(len(out) - 1, -1, -1):
        c = out[i]["content"]
        if not isinstance(c, list):
            continue
        parts = []
        for p in reversed(c):
            if p.get("type") == "image":
                seen += 1
                if seen > keep:
                    p = {"type": "text", "text": "[earlier photo omitted]"}
            parts.append(p)
        out[i] = dict(out[i], content=parts[::-1])
    return out


class Session:
    def __init__(self, vlm, max_steps, keep_images, run_dir, native_tools=False, prompt_path=None):
        self.vlm, self.max_steps, self.keep_images, self.run_dir = vlm, max_steps, keep_images, run_dir
        self.native_tools = native_tools
        self.system = system_prompt(native_tools, prompt_path)
        self.reset()
        os.makedirs(run_dir, exist_ok=True)
        self.log = open(os.path.join(run_dir, "transcript.jsonl"), "a")
        self.photo_n = 0

    def reset(self):
        self.messages = [{"role": "system", "content": self.system}]

    def record(self, **ev):
        self.log.write(json.dumps({"t": round(time.time(), 2), **ev}) + "\n")
        self.log.flush()

    def save_images(self, name, imgs):
        paths = []
        for cap, img in imgs:
            self.photo_n += 1
            p = os.path.join(self.run_dir, f"{self.photo_n:03d}_{name}.jpg")
            img.save(p, "JPEG", quality=85)
            paths.append(p)
        return paths

    def run_task(self, task):
        print(f"\n=== task: {task}", flush=True)
        self.record(event="task", text=task)
        self.messages.append({"role": "user", "content": task})
        for step in range(1, self.max_steps + 1):
            t0 = time.time()
            reply = self.vlm.chat(prune_images(self.messages, self.keep_images))
            if reply.message is not None and (self.native_tools or reply.name):
                self.messages.append(reply.message)
                thought, name, args = reply.text.strip(), reply.name, reply.args
            else:
                self.messages.append({"role": "assistant", "content": reply.text})
                thought, name, args = parse_reply(reply.text)
            if thought:
                print(thought, flush=True)
            if name is None:
                print(f"[no tool call, stopping after {step} steps]", flush=True)
                self.record(event="final", text=reply.text)
                tools.release_control()
                return
            print(f"  → {name} {json.dumps(args)}   ({time.time() - t0:.1f} s thinking)", flush=True)
            text, imgs = tools.run(name, args)
            paths = self.save_images(name, imgs)
            print("    " + text.replace("\n", " | ")[:400] + (f"  [{len(imgs)} image(s)]" if imgs else ""), flush=True)
            self.record(event="step", n=step, thought=thought, tool=name, args=args, result=text, images=paths)
            if name == "finish":
                print(f"[done in {step} steps]", flush=True)
                return
            calls = (reply.message or {}).get("tool_calls") if reply.message else None
            if calls:
                # The tool message answers the function call. Photos follow as a user turn:
                # a tool message itself cannot carry the images.
                self.messages.append({"role": "tool", "tool_call_id": calls[0]["id"], "name": name, "content": text})
                if imgs:
                    content = [{"type": "text", "text": "Photos from this tool:"}]
                    for cap, img in imgs:
                        content += [{"type": "text", "text": cap}, {"type": "image", "image": img}]
                    self.messages.append({"role": "user", "content": content})
                continue
            content = [{"type": "text", "text": f"[result of {name}]\n{text}"}]
            for cap, img in imgs:
                content += [{"type": "text", "text": cap}, {"type": "image", "image": img}]
            self.messages.append({"role": "user", "content": content})
        print(f"[step limit {self.max_steps} reached; stopping the dog]", flush=True)
        tools.stop()
        tools.release_control()
        self.record(event="step_limit")


def install_trials(limit):
    """Refuse a desk past the trial limit. where_is counts as the desk it will drive to."""
    state = {"visited": []}
    original = tools.run

    def destination(name, args):
        args = args or {}
        if name == "where_is":
            try:
                graph, _missing = tools._load_scene(args.get("scene") or "")
                obj, _why = tools._match_object(graph, args.get("object_id", ""))
            except (OSError, ValueError):
                return "unknown"
            return obj.place_id if obj is not None else "unknown"
        if name == "go_to":
            if args.get("place"):
                return str(args["place"])
            if args.get("x") is not None or args.get("y") is not None:
                return "coordinates"
        return None

    def run(name, args):
        dest = destination(name, args)
        visited, why = trial_decision(state["visited"], limit, dest)
        state["visited"] = visited
        if why:
            return why, []
        return original(name, args)

    tools.run = run
    return state


def log_search(run_dir, task, visited):
    """Append one line for this ask. Search time is from the task start until finish."""
    t0 = t1 = None
    finish = {}
    transcript = os.path.join(run_dir, "transcript.jsonl")
    if os.path.isfile(transcript):
        with open(transcript, encoding="utf-8") as f:
            for line in f:
                ev = json.loads(line)
                if ev.get("event") == "task" and t0 is None:
                    t0 = ev.get("t")
                if ev.get("tool") == "finish":
                    t1 = ev.get("t")
                    finish = ev.get("args") or {}
                elif ev.get("event") in ("step_limit", "final") and t1 is None:
                    t1 = ev.get("t")
    if t0 is not None and t1 is None:
        t1 = time.time()
    rec = {
        "t": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": task,
        "scene": os.environ.get("GO2_SCENE", ""),
        "search_time_s": None if t0 is None or t1 is None else round(float(t1) - float(t0), 2),
        "found": bool(finish.get("found")),
        "place": finish.get("place", "") or "",
        "summary": finish.get("summary", "") or "",
        "trials": list(visited),
        "run": run_dir,
    }
    with open(os.path.join(run_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    log_path = os.environ.get("GO2_TIME_LOG")
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"[time] search_time_s={rec['search_time_s']} found={rec['found']} "
          f"place={rec['place'] or '-'} trials={','.join(rec['trials']) or '-'}", flush=True)
    if log_path:
        print(f"[time] {log_path}", flush=True)
    return rec


def main():
    backend = os.environ.get("QWEN_BACKEND", "local")
    model = os.environ.get("QWEN_MODEL") or ("gpt-4o" if backend == "openai" else "Qwen/Qwen3-VL-8B-Instruct")
    url = os.environ.get("QWEN_URL") or ("https://api.openai.com/v1" if backend == "openai" else None)
    ap = argparse.ArgumentParser(description="Go2 navigation agent (ask_qwen.sh or ask_gpt.sh)")
    ap.add_argument("task", nargs="*", help="what to do; empty = interactive")
    ap.add_argument("--backend", choices=("local", "openai"), default=backend)
    ap.add_argument("--model", default=model)
    ap.add_argument("--url", default=url, help="OpenAI-compatible server (backend=openai)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--keep-images", type=int, default=6, help="most recent photos kept in the model's context")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    a = ap.parse_args()

    trials = int(os.environ.get("GO2_TRIALS", "0") or "0")
    trial_state = install_trials(trials) if trials else {"visited": []}
    prompt = os.environ.get("GO2_PROMPT") or None
    if os.environ.get("GO2_BASELINE") == "1" and not prompt:
        prompt = os.path.join(HERE, "search_prompt.md")

    if not tools.console_up():
        sys.exit(f"The console isn't running at {tools.CONSOLE}: start it with ./start_console.sh")
    if a.backend == "openai" and "api.openai.com" in (a.url or "") and not os.environ.get("GO2_AGENT_NAME"):
        tools.CLIENT = "gpt-agent"
    from vlm import make_backend
    vlm = make_backend(a.backend, a.model, a.url, a.device, a.max_new_tokens, tools=openai_tools())
    run_dir = os.path.join(a.runs, time.strftime("%Y%m%d_%H%M%S"))
    s = Session(vlm, a.max_steps, a.keep_images, run_dir, native_tools=getattr(vlm, "native_tools", False),
                prompt_path=prompt)
    print(f"[log] {run_dir}", flush=True)
    if os.environ.get("GO2_SCENE"):
        print(f"[scene] {os.environ['GO2_SCENE']}", flush=True)
    if trials:
        print(f"[trials] {trials} desks", flush=True)
    pending = {"task": None, "logged": True}

    def finish_log(task):
        log_search(run_dir, task, trial_state["visited"])
        pending["logged"] = True

    try:
        if a.task:
            text = " ".join(a.task)
            pending = {"task": text, "logged": False}
            s.run_task(text)
            finish_log(text)
            return
        print("Type a task for the dog. /reset forgets the conversation, /quit exits.", flush=True)
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line == "/quit":
                break
            if line == "/reset":
                s.reset()
                trial_state["visited"] = []
                print("[memory cleared]")
                continue
            pending = {"task": line, "logged": False}
            s.run_task(line)
            finish_log(line)
    except KeyboardInterrupt:
        print("\n[interrupted: stopping the dog]", flush=True)
    finally:
        if pending["task"] and not pending["logged"]:
            finish_log(pending["task"])
        tools.stop()
        tools.release_control()


if __name__ == "__main__":
    main()

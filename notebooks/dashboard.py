"""THE TRAINING DASHBOARD
Put a text in, push Train, and watch a machine learn from zero.
The machine is a copy of the code that you wrote in Chapters 1 to 4. This file only shows the numbers.
The look is Haze Mist.

Start it from Chapter 6. Or type in a terminal:  python dashboard.py
"""
import json, math, os, platform, re, subprocess, threading, time

import gradio as gr
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                    # The chapter code opens its files from this folder.
torch.set_num_threads(4)          # Use only a part of the processor. The computer stays cooler.


# ---- 1. Load your code from the chapter files ----
def your_code():
    """Take the code of Chapters 1 to 3, and the function measure_mistake of Chapter 4."""
    cells = json.load(open(os.path.join(HERE, "Chapter 4 - Train the model.ipynb")))["cells"]
    texts = ["".join(cell["source"]) for cell in cells]
    hidden = next(text for text in texts if text.startswith("# HELPER"))
    chapters_1_to_3 = hidden[hidden.index("# ---- 3."):hidden.rindex("\n\n\ndisplay(HTML(STYLE")]
    measure = next(text for text in texts if text.startswith("def measure_mistake")).split("\n\n\n")[0]
    code = {}
    exec(chapters_1_to_3 + "\n\n\n" + measure, code)
    return code


CODE = your_code()
BOOK = CODE["book"]
state = {"running": False, "stop": False, "numbers": None, "length": 64, "batch": 16}    # batch: exercises in one correction.
one_training = threading.Lock()          # Only one training at one time. The computer stays cooler.

# The colors of Haze Mist.
INK, MUTED, STORY, GOOD, BAD, CARE, LIME = "#15171a", "#5b6168", "#1d6fb8", "#1f7a3a", "#b42318", "#a88600", "#d8f24a"


# ---- 2. Small tools ----
def heat_of_computer():
    """Ask macOS if the computer is too hot. Returns (words, too_hot)."""
    try:
        answer = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return "not available", False
    if not answer.strip():
        return "not available", False
    for line in answer.splitlines():                                  # Older Macs give a speed limit in percent.
        if "CPU_Speed_Limit" in line and line.split("=")[-1].strip().isdigit():
            limit = int(line.split("=")[-1])
            return ("normal", False) if limit >= 100 else (f"TOO HOT (speed limit {limit}%)", True)
    levels = [int(level) for level in re.findall(r"(?:Thermal|Performance) Warning Level\s*=\s*(\d+)", answer)]
    if any(levels):
        return "TOO HOT (macOS gives a warning)", True
    known = levels or "No thermal warning level" in answer
    return ("normal", False) if known else ("not available", False)


def fixed_parts(pages, length, most=24):
    """Take the same parts of the text each time. Then we can compare the measurements."""
    count = max(1, min(most, (len(pages) - 1) // length))
    starts = [round(i * (len(pages) - length - 1) / max(1, count - 1)) for i in range(count)]
    sees = torch.stack([pages[s:s + length] for s in starts])
    answers = torch.stack([pages[s + 1:s + length + 1] for s in starts])
    return sees, answers


def longest_copied_run(new_text, learned_text):
    """How many words in a row did the machine copy from the text that it learned from?"""
    words, best = new_text.split(), 0
    for start in range(len(words)):
        end = start + best + 1
        while end <= len(words) and f" {' '.join(words[start:end])} " in learned_text:      # Full words only.
            best, end = end - start, end + 1
    return best


def step_size_at(step, corrections, largest=0.004):
    """The plan for the step size, as in Chapter 4."""
    warm = min(40, max(1, corrections // 10))
    if step < warm:
        return largest * (step + 1) / warm
    done = min(1, (step - warm) / max(1, corrections - warm))
    return largest * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done)))


def whole_letters(text):
    """One piece can end in the middle of a letter. Python shows that as a broken mark. Remove the mark."""
    return text.replace("\ufffd", "")


# ---- 3. What the page shows ----
def card(title, value, industry, question, answer, color=INK, unit=""):
    """One number, and below it the metacommentary: one small question with a short answer, in italics."""
    number, rest = (value.split("<", 1) + [""])[:2]                  # The number is before a possible arrow.
    number = number.replace(".", '<span class="point">.</span>')     # The dot font shows a weak point. Use the text font for it.
    rest = "<" + rest if rest else ""
    unit = f'<span class="unit">{unit}</span>' if unit else ""
    return (f'<div class="card"><div class="title">{title}</div><div class="value" style="color:{color}">{number}{unit}{rest}</div>'
            f'<div class="industry">{industry}</div><div class="why"><b>{question}</b>{answer}</div></div>')


def arrow(now, before, lower_is_better=True):
    if before is None or abs(now - before) < 0.005:
        return ""
    good = (now < before) == lower_is_better
    return f' <span style="color:{GOOD if good else BAD};font-size:22px">{"&darr;" if now < before else "&uarr;"}</span>'


def all_cards(m, before):
    b = before or {}
    source = m.get("source", "your text")                            # "your text" or "the book".
    gap_color = GOOD if m["gap"] < 0.5 else CARE if m["gap"] < 1.0 else BAD
    copy_color = GOOD if m["copied"] <= 5 else CARE if m["copied"] <= 9 else BAD
    return '<div class="cards">' + "".join([
        card("Mistake on new pages", f'{m["unseen"]:.2f}{arrow(m["unseen"], b.get("unseen"))}', "validation loss",
             "Why this number?", "It is the honest test. The machine never saw these pages. Lower is better.", STORY),
        card("Mistake on the text that it learned from", f'{m["seen"]:.2f}{arrow(m["seen"], b.get("seen"))}', "training loss",
             "Why is it not enough?", "A machine can memorize its text. Then this is low, and the machine is still bad.", INK),
        card("The gap", f'{m["gap"]:.2f}', "generalization gap, overfitting",
             "Why do we care?", "Small: it learned the language. Large: it memorized the text.", gap_color),
        card("As unsure as a pick from", f'{m["choices"]:,.0f}', "perplexity",
             "What does it mean?", "The machine hesitates between this many pieces. It starts at 50,257. Fewer is better.", unit="pieces"),
        card("Longest copied run", f'{m["copied"]}', "memorization check",
             "Why do we check?", f"A long run means that the machine copies {source}. Short is good.", copy_color, unit="words"),
        card("Times through the text", f'{m["passes"]:.1f}', f'epochs · {m["learns_from"]:,} pieces to learn from',
             "Is more better?", "No. Many times through a small text makes the machine memorize it."),
        card("Time", f'{m["seconds"]:.0f}', f'{m["speed"]:.1f} corrections each second', "How far is it?", f'Correction {m["step"]:,} of {m["corrections"]:,}.', unit="s"),
        card("Heat of the computer", m["heat"], "thermal state (from macOS)",
             "Why is this here?", "Training makes the computer hot. If macOS gives a warning, the training stops.", BAD if m["too_hot"] else GOOD),
    ]) + "</div>"


def verdict(history):
    now = history[-1]
    source = now.get("source", "your text")                          # "your text" or "the book".
    if len(history) < 3:
        return "**The training started.** Look at the two lines in the chart. Both must go down."
    best = min(h["unseen"] for h in history)
    if now["unseen"] > best + 0.08 and now["seen"] < history[-3]["seen"]:
        return (f"**Stop here.** The mistake on new pages was {best:.2f} and it goes up again ({now['unseen']:.2f}), "
                f"while the other line still goes down. The machine now memorizes {source}. More training makes it worse.")
    if now["gap"] > 1.0:
        return (f"**The gap is large ({now['gap']:.2f}).** The machine memorizes {source}. "
                "Give it more text, or make the machine smaller, or stop earlier.")
    if now["unseen"] > best + 0.08:
        return f"**The mistake on new pages goes up** (from {best:.2f} to {now['unseen']:.2f}). Look at the chart. If it continues, stop."
    if now["gap"] >= 0.5:
        return f"**The gap grows ({now['gap']:.2f}).** The machine starts to memorize {source}. More text helps."
    if now["unseen"] > 7:
        return "**It only starts.** The machine learns which pieces are frequent. Sentences come later."
    return (f"**It learns.** Both lines go down and the gap is small ({now['gap']:.2f}). "
            "More text, or more corrections, can make it better.")


def chart_of(history):
    rows = []
    for h in history:
        rows.append({"Corrections": h["step"], "Mistake": round(h["seen"], 3), "Measured on": "the text that it learned from"})
        rows.append({"Corrections": h["step"], "Mistake": round(h["unseen"], 3), "Measured on": "new pages"})
    return pd.DataFrame(rows)


# ---- 4. The training. These are the same steps as in Chapter 4. ----
def train(own_text, text_file, start_text, floors, corrections, length):
    if not one_training.acquire(blocking=False):
        words = "**A training runs already.** Wait until it ends, or push Stop."
        if state.get("measuring"):
            words = "**The page measures this computer now.** Push Train again in some seconds."
        gr.Warning(words.replace("**", ""))                          # A small window. The running training cannot write over it.
        yield words, gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return
    try:
        yield from train_now(own_text, text_file, start_text, floors, corrections, length)
    finally:
        one_training.release()


def read_file(path):
    """Read a text file. Some files are not in the usual format (UTF-8), so we try others."""
    raw = open(path, "rb").read()
    try:
        return raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def train_now(own_text, text_file, start_text, floors, corrections, length):
    text = (own_text or "").strip()                                   # The text in the box is first. The file is second.
    if not text and text_file:
        text = read_file(text_file).strip()
    name = "your text" if text else "the book of the course"
    text = text or BOOK
    floors, corrections, length = int(floors), int(corrections), int(length)

    cutter = CODE["text_cutter"]
    pages = torch.tensor(cutter.encode(text, disallowed_special=()))
    cut = int(len(pages) * 0.9)
    learning_pages, new_pages = pages[:cut], pages[cut:]              # The last 10% are the new pages.
    if len(new_pages) < length + 2:
        need = (length + 2) * 10
        yield (f"**Your text is too short.** It has {len(pages):,} pieces. It needs {need:,} pieces or more "
               f"(about {need * 4:,} letters). Put in more text, or make 'Pieces at one time' smaller."), empty_cards(), None, "", NO_TRAINING      # Remove the old result, chart and text.
        return
    learned_text = " " + " ".join(cutter.decode(learning_pages.tolist()).split()) + " "
    start_text = start_text.strip() or ("Once upon a time" if text is BOOK else " ".join(text.split()[:3])[:60])
    start_text = start_text.replace("<|", "< |")                     # The text cutter does not accept this special mark.

    heat, too_hot = heat_of_computer()
    if too_hot:
        yield f"**The computer is too hot ({heat}).** Let it cool down, then push Train again.", gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return

    # Make a new machine with random numbers. This is Chapter 3.
    numbers, tables, small_lists, helper = new_machine(floors)
    how_many = sum(table.numel() for table in numbers.values())

    check_seen = fixed_parts(learning_pages, length)
    check_new = fixed_parts(new_pages, length)
    measure_each = max(10, corrections // 20)
    history, story = [], ""
    state.update(running=True, stop=False, numbers=None, length=length)
    started = time.time()
    try:
        for step in range(corrections + 1):
            if step % measure_each == 0 or step == corrections or state["stop"]:
                with torch.no_grad():
                    seen = CODE["measure_mistake"](*check_seen, numbers).item()
                    unseen = CODE["measure_mistake"](*check_new, numbers).item()
                story = whole_letters(CODE["write"](start_text, 40, numbers, longest=length))
                heat, too_hot = heat_of_computer()
                seconds = time.time() - started
                read = step * state["batch"] * length
                now = dict(step=step, corrections=corrections, seen=seen, unseen=unseen, gap=unseen - seen, choices=math.exp(min(unseen, 20)),
                           copied=longest_copied_run(story[len(start_text):], learned_text), read=read, pieces=len(pages), learns_from=len(learning_pages),
                           passes=read / len(learning_pages), seconds=seconds, speed=step / max(seconds, 0.001), heat=heat, too_hot=too_hot,
                           source="the book" if text is BOOK else "your text")
                before = history[-1] if history else None
                history.append(now)
                end = step == corrections or state["stop"] or too_hot
                if too_hot:
                    status = f"**Stopped: the computer is too hot ({heat}).** The machine of correction {step:,} is kept."
                elif state["stop"]:
                    status = f"**Stopped by you at correction {step:,}.** You can use the machine below."
                elif end:
                    status = f"**Finished.** {corrections:,} corrections on {name} in {seconds:.0f} seconds. You can use the machine below."
                else:
                    status = f"**Training on {name}:** correction {step:,} of {corrections:,}. The machine has {how_many:,} numbers and {floors} floors."
                yield status, all_cards(now, before), chart_of(history), story, verdict(history)
                if end:
                    break

            for group in helper.param_groups:
                group["lr"] = step_size_at(step, corrections)
            correct_one_time(learning_pages, length, numbers, tables, small_lists, helper)
    finally:
        state.update(running=False, stop=False, numbers={n: t.detach() for n, t in numbers.items()})


# ---- 5. This computer: find its parts, measure its speed, suggest settings ----
def new_machine(floors):
    """Make a new machine with random numbers. This is Chapter 3."""
    torch.manual_seed(1)
    numbers = CODE["numbers"] = {}
    numbers["meaning table"] = CODE["random_table"](50257, CODE["SIZE"])
    for floor in range(1, floors + 1):
        CODE["add_floor"](floor)
    numbers["last size stretch"] = torch.ones(CODE["SIZE"])
    for table in numbers.values():
        table.requires_grad_(True)
    tables = [table for table in numbers.values() if table.dim() == 2]
    small_lists = [table for table in numbers.values() if table.dim() == 1]
    helper = torch.optim.AdamW([{"params": tables, "weight_decay": 0.1}, {"params": small_lists, "weight_decay": 0.0}])
    return numbers, tables, small_lists, helper


def correct_one_time(learning_pages, length, numbers, tables, small_lists, helper):
    """One correction. This is Chapter 4, Stage 2."""
    sees, answers = CODE["get_exercises"](learning_pages, state["batch"], length)
    mistake = CODE["measure_mistake"](sees, answers, numbers)      # 1. Guess, and measure the mistake.
    mistake.backward()                                             # 2. Find all the directions.
    torch.nn.utils.clip_grad_norm_(tables + small_lists, 1.0)
    helper.step()                                                  # 3. Correct all the numbers.
    helper.zero_grad()                                             # 4. Forget the directions.


def ask_the_system(key):
    """Ask macOS for one fact. On other systems the answer is empty."""
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def measure_speed():
    """Do some real corrections at 3 sizes and measure the time of one correction. From the 3 times we find 3 costs:
    a fixed cost, a cost for each piece, and a cost for each piece on each floor."""
    pages = torch.tensor(CODE["text_cutter"].encode(BOOK[:200000], disallowed_special=()))
    seconds = []
    for floors, length in ((2, 32), (3, 64), (6, 128)):             # A small, a middle and the largest machine.
        parts = new_machine(floors)
        times = []
        for _ in range(6):
            start = time.time()
            correct_one_time(pages, length, *parts)
            times.append(time.time() - start)
        seconds.append(sorted(times[1:])[2] / 0.85)                  # The first try is a warm-up. Take the middle time of the other 5.
    small, middle, large = seconds                                   # 0.85: the training also measures and writes.
    each_floor = max(0, ((large - middle) - 2 * (middle - small)) / 320)
    each_piece = max(0, (middle - small - 128 * each_floor) / 32)
    fixed = max(0, small - 32 * each_piece - 64 * each_floor)
    return fixed, each_piece, each_floor


def seconds_each(floors, length, batch):
    """The time of one correction, from the 3 costs. More pieces or floors: more time."""
    fixed, each_piece, each_floor = computer.get("costs") or (0.007, 0.0013, 0.00005)
    return max(0.005, fixed + (each_piece + each_floor * floors) * length * batch / 16)


computer = {}                                       # We look at the computer one time only.


def this_computer():
    """Find the parts of this computer and its speed."""
    if computer:
        return computer
    if not one_training.acquire(blocking=False):    # A training runs. Do not measure now.
        return None
    state["measuring"] = True
    try:
        try:
            memory = int(ask_the_system("hw.memsize")) / 2 ** 30
        except ValueError:
            try:
                memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
            except (ValueError, OSError, AttributeError):
                memory = 0
        graphics = "Apple GPU" if torch.backends.mps.is_available() else "NVIDIA GPU" if torch.cuda.is_available() else ""
        costs = measure_speed()
        found = dict(chip=ask_the_system("machdep.cpu.brand_string") or platform.processor() or platform.machine(),
                     system=f"{platform.system().replace('Darwin', 'macOS')} {platform.mac_ver()[0] or platform.release()}",
                     cores=os.cpu_count() or 1, fast_cores=ask_the_system("hw.perflevel0.physicalcpu"), memory=memory, graphics=graphics,
                     costs=costs, speed=1 / (costs[0] + 64 * costs[1] + 192 * costs[2]),     # speed: 3 floors, 64 pieces.
                     heat=heat_of_computer()[0])
        computer.update(found)
    finally:
        state["measuring"] = False
        one_training.release()
    return computer


def seconds_for(floors, corrections, length):
    """Estimate the time of a training. We measured 3 sizes. The other sizes are between them."""
    return corrections * seconds_each(floors, length, state["batch"])


def suggestion():
    """Select all the settings for this computer. The training must need about 1 minute."""
    speed, memory = computer["speed"], computer["memory"]            # The speed is for 3 floors, 64 pieces, 16 exercises.
    small_memory = 0 < memory < 6
    if speed >= 5 and not small_memory:
        floors, length, batch = 3, 64, 16                            # A fast computer: the machine of the course.
    elif speed >= 2:
        floors, length, batch = 2, 64, 16                            # A medium computer: one floor less.
    else:
        floors, length, batch = 2, 32, 8                             # A slow computer: also shorter and fewer exercises.
    state["batch"] = batch
    each_second = 1 / seconds_each(floors, length, batch)
    corrections = int(min(1500, max(300, round(each_second * 70 / 100) * 100)))
    return floors, corrections, length


def limits():
    """The largest values that are sensible on this computer: a training of 10 minutes or less."""
    speed = computer["speed"]
    most_floors = 6 if speed >= 5 else 4 if speed >= 2 else 3
    most_length = 128 if speed >= 5 else 64
    most_in_time = 600 / seconds_each(most_floors, most_length, state["batch"])        # 600 seconds, with the largest machine.
    most_corrections = int(min(3000, max(500, round(most_in_time / 100) * 100)))
    return most_floors, most_corrections, most_length


def say_time(seconds):
    return f"about {seconds:.0f} seconds" if seconds < 90 else f"about {seconds / 60:.0f} minutes"


def look_at_computer():
    """Runs when the page opens: show the computer, and set the suggested settings."""
    found = this_computer()
    if found is None:
        return '<div class="computer"><div class="why"><b>A training runs now.</b>The page measures this computer when you open it again.</div></div>', gr.skip(), gr.skip(), gr.skip(), gr.skip()
    floors, corrections, length = suggestion()
    most_floors, most_corrections, most_length = limits()
    cores = f'{found["cores"]} cores' + (f' ({found["fast_cores"]} fast)' if found["fast_cores"] else "")
    facts = [found["chip"], cores] + ([f'{found["memory"]:.0f} GB memory'] if found["memory"] else []) + [found["system"], f'heat: {found["heat"]}']
    graphics = (f' It has an {found["graphics"]}. This page does not use it: the machine is small, and the processor is fast enough.' if found["graphics"] else "")
    page = ('<div class="computer"><div class="facts">' + "".join(f"<span>{fact}</span>" for fact in facts) + "</div>"
            f'<div class="speed"><b>{f'{found["speed"]:.1f}'.replace(".", '<span class="point">.</span>')}</b> corrections each second, measured now on this computer</div>'
            f'<div class="suggest">Suggested: <b>{floors} floors, {corrections:,} corrections, {length} pieces at one time</b>. '
            f'That needs {say_time(seconds_for(floors, corrections, length))}. The settings below are already set to this.</div>'
            f'<div class="suggest small">Also set for this computer: {state["batch"]} exercises in each correction. '
            f'The sliders stop at {most_floors} floors, {most_corrections:,} corrections and {most_length} pieces.</div>'
            f'<div class="why"><b>Why does the computer matter?</b>A faster computer makes more corrections in the same time. More corrections make a better machine.{graphics}</div></div>')
    return (page, gr.update(value=floors, maximum=most_floors), gr.update(value=corrections, maximum=most_corrections),
            gr.update(value=length, maximum=most_length), time_note(floors, corrections, length))


def use_suggestion():
    if not computer:
        return gr.skip(), gr.skip(), gr.skip()
    return suggestion()


def time_note(floors, corrections, length):
    """The small text below the Train button."""
    if state["running"]:
        return gr.skip()                                              # A training runs: keep its status line.
    seconds = seconds_for(int(floors), int(corrections), int(length))
    care = " That is long. Watch the heat card." if seconds > 300 else ""
    return f"**Ready.** With these settings the training needs {say_time(seconds)} on this computer.{care}"


def stop():
    if state["running"]:
        state["stop"] = True
        return "**Stopping...** The training ends at the next correction."
    return gr.skip()


def let_it_write(start_text, how_many, luck=1.0):
    if state["running"]:
        return "Wait until the training ends."
    if state["numbers"] is None:
        return "Train a machine first. Then it can write here."
    start_text = (start_text.strip() or "The").replace("<|", "< |")
    return whole_letters(CODE["write"](start_text, int(how_many), state["numbers"], longest=state["length"], luck=float(luck)))


# ---- 5. The page ----
# The look: Haze Mist (the light Haze theme). All values are Haze tokens.
CSS = """
body,gradio-app{background:#eef0f2!important}
gradio-app{background-image:radial-gradient(60% 80% at 18% 8%,rgba(156,200,236,.75),transparent 70%),radial-gradient(55% 75% at 90% 95%,rgba(156,200,236,.45),transparent 70%)!important;background-attachment:fixed!important}
.gradio-container{background:transparent!important;max-width:1180px!important;margin:0 auto!important;padding:32px 24px 64px!important;font-family:"Manrope",system-ui,sans-serif!important;color:#15171a}
#top h1{font-size:40px;line-height:44px;font-weight:400;letter-spacing:-.01em;margin:0 0 6px}
#top p{color:#5b6168;font-size:15px;line-height:22px;margin:0 0 4px}
.part h2{font-size:24px;line-height:30px;font-weight:500;margin:24px 0 2px}
.part p{color:#5b6168;font-size:15px;line-height:22px;margin:0}
button.primary,button.stop,button.secondary{border-radius:999px!important;font-weight:600!important;min-height:48px}
button.primary:hover{box-shadow:0 0 0 1px rgba(21,23,26,.06),0 8px 24px rgba(216,242,74,.7)!important}
#status p{font-size:15px;color:#5b6168;margin:0}
#verdict{background:#ffffff;border-left:6px solid #d8f24a;border-radius:16px;padding:16px 20px;box-shadow:0 12px 32px rgba(21,23,26,.10)}
#verdict p{font-size:17px;line-height:25px;margin:0;color:#15171a}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}
@media (max-width:1000px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
.card{background:#ffffff;border-radius:16px;padding:18px 20px;box-shadow:0 12px 32px rgba(21,23,26,.10)}
.card .title{font-weight:600;color:#15171a;font-size:13px;line-height:18px;min-height:36px}
.card .value{font-family:"Doto","Manrope",ui-monospace,monospace;font-size:28px;line-height:36px;font-weight:700;margin:4px 0 2px}
.card .value{white-space:nowrap}
.point{font-family:"Manrope",system-ui,sans-serif;font-weight:700}
.card .unit{font-family:"Manrope",system-ui,sans-serif;font-size:15px;font-weight:600;margin-left:6px}
.card .industry{color:#5b6168;font-size:12px;line-height:16px;font-weight:500;margin-bottom:10px}
.card .why{font-style:italic;color:#5b6168;font-size:13px;line-height:19px;border-top:1px solid rgba(21,23,26,.10);padding-top:10px}
.card .why b{display:block;color:#15171a;font-weight:600;margin-bottom:2px}
#cards{padding:0!important;background:transparent!important;box-shadow:none!important;overflow:visible!important}
#top,.part,#status,#foot{padding:0 4px!important;overflow:visible!important}
#guide table,#guide thead,#guide tbody,#guide tr{border:0!important;outline:0!important;box-shadow:none!important}
#cards *:not(.card):not(.card *):not(.cards){padding:0!important}
#chart{overflow:visible!important;padding-bottom:28px!important}
#computer{padding:0!important;background:transparent!important;box-shadow:none!important;overflow:visible!important}
#computer *:not(.computer):not(.computer *){padding:0!important}
.computer{background:#ffffff;border-radius:16px;padding:18px 20px;box-shadow:0 12px 32px rgba(21,23,26,.10)}
.computer .facts{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}
.computer .facts span{background:#eef0f2;border-radius:999px;padding:6px 12px;font-size:13px;font-weight:600;color:#15171a}
.computer .speed{font-size:15px;color:#5b6168;margin-bottom:6px}
.computer .speed b{font-family:"Doto","Manrope",ui-monospace,monospace;font-size:28px;line-height:36px;font-weight:700;color:#15171a;margin-right:8px}
.computer .suggest{font-size:15px;line-height:22px;color:#15171a;margin-bottom:12px}
.computer .suggest.small{font-size:13px;line-height:19px;color:#5b6168}
.computer .why{font-style:italic;color:#5b6168;font-size:13px;line-height:19px;border-top:1px solid rgba(21,23,26,.10);padding-top:10px}
.computer .why b{color:#15171a;font-weight:600;margin-right:8px}
#story textarea{font-size:17px;color:#15171a;line-height:1.5}
#guide{background:#ffffff;border-radius:16px;padding:8px 20px 16px;box-shadow:0 12px 32px rgba(21,23,26,.10)}
#guide table{width:100%;border-collapse:collapse;border:0!important;margin:0}
#guide th,#guide td{border:0!important;border-bottom:1px solid rgba(21,23,26,.10)!important;padding:12px 12px 12px 0;text-align:left;vertical-align:top;font-size:14px;line-height:20px;background:transparent!important}
#guide th{font-size:13px;font-weight:600;color:#5b6168}
#guide tr:last-child td{border-bottom:0!important}
#guide p{margin:12px 0 0;font-size:15px}
#foot p{color:#5b6168;font-size:13px}
footer{display:none!important}
"""
LIGHT = "() => { const u = new URL(window.location); if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u) } }"
SHADOW = "0 12px 32px rgba(21,23,26,.10)"
HAZE = gr.themes.Base(primary_hue="slate", neutral_hue="slate", radius_size="lg", font=["Manrope", "system-ui", "sans-serif"]).set(
    body_background_fill="#eef0f2", body_text_color=INK, body_text_color_subdued=MUTED,
    block_background_fill="#ffffff", block_border_width="0px", block_shadow=SHADOW, block_radius="16px", block_padding="16px 20px",
    block_label_background_fill="#ffffff", block_label_border_width="0px", block_label_text_color=MUTED, block_label_text_weight="600",
    block_title_text_color=INK, block_title_text_weight="600", block_info_text_color=MUTED,
    input_background_fill="#eef0f2", input_border_width="0px", input_radius="10px", input_shadow="none",
    button_primary_background_fill=INK, button_primary_background_fill_hover=INK, button_primary_text_color="#ffffff", button_primary_border_color=INK,
    button_secondary_background_fill="#ffffff", button_secondary_background_fill_hover="#ffffff", button_secondary_text_color=INK,
    button_secondary_border_color="rgba(21,23,26,.10)", slider_color=INK, layout_gap="16px")


NO_TRAINING = "**No training yet.** Push Train. This sentence then tells you if the machine learns or memorizes."


def empty_cards():
    """The cards before the first training. They already show the questions."""
    nothing = dict(unseen=0, seen=0, gap=0, choices=0, copied=0, passes=0, learns_from=0, seconds=0, speed=0, step=0, corrections=0, heat="--", too_hot=False)
    filled = re.sub(r'<div class="value"[^>]*>.*?</div>', '<div class="value" style="color:#b4c1cc">--</div>', all_cards(nothing, None))
    return filled.replace("epochs · 0 pieces to learn from", "epochs").replace("0.0 corrections each second", "seconds").replace("Correction 0 of 0.", "Push Train.")


def part(title, text):
    """One heading of the page."""
    return gr.Markdown(f"## {title}\n{text}", elem_classes="part")


with gr.Blocks(analytics_enabled=False, title="Training dashboard") as window:
    gr.Markdown("# Train a machine from zero\nHow to create ChatGPT from scratch · by kvk Satish\n\n"
                "This page trains a copy of the machine that you built in Chapters 1 to 4.", elem_id="top")

    part("This computer", "The page looked at your computer and measured its speed.")
    computer_box = gr.HTML('<div class="computer"><div class="why"><b>One moment.</b>The page measures the speed of this computer.</div></div>', elem_id="computer")

    part("1. Choose the text and the machine", "Leave the text empty to use the book of the course. Then push Train.")
    with gr.Row(equal_height=True):
        with gr.Column(scale=3):
            own_text = gr.Textbox(label="Your text. If the box has text, the file is not used.", lines=9,
                                  placeholder="Paste a long text here: 3,000 letters or more (one or two full pages). Or load a .txt file below.")
            text_file = gr.File(label="Or load a .txt file", file_types=[".txt"], type="filepath", height=150)
        with gr.Column(scale=2):
            floors = gr.Slider(1, 6, value=3, step=1, label="Floors of the machine", info="More floors: a larger machine. It learns more, and it is slower.")
            corrections = gr.Slider(100, 3000, value=600, step=100, label="Corrections", info="More corrections: it learns more, and it needs more time.")
            length = gr.Slider(16, 128, value=64, step=16, label="Pieces at one time", info="How many pieces the machine reads at one time.")
            start_text = gr.Textbox(label="The sample starts with", placeholder="Empty: Once upon a time / the first words of your text")
    with gr.Row():
        train_button = gr.Button("Train", variant="primary", scale=4)
        auto_button = gr.Button("Use the suggested settings", variant="secondary", scale=2)
        stop_button = gr.Button("Stop", variant="secondary", scale=1)
    status = gr.Markdown("**Ready.** Push Train.", elem_id="status")

    part("2. Read the result", "The sentence tells you what the numbers mean now. Each card answers one question.")
    what_it_means = gr.Markdown(NO_TRAINING, elem_id="verdict")
    cards = gr.HTML(empty_cards(), elem_id="cards")
    chart = gr.LinePlot(None, x="Corrections", y="Mistake", color="Measured on", color_map={"new pages": STORY, "the text that it learned from": INK},
                        title="Blue: new pages. Dark: the text that it learned from.", height=360,
                        label="What must I see? Both lines go down together. If the blue line goes up again: stop.", show_label=True, elem_id="chart")
    story = gr.Textbox(label="What the machine writes now (it changes while the machine learns)", lines=4, elem_id="story")

    part("3. Use your machine", "When the training ends, give the machine a start. It continues the text.")
    with gr.Row(equal_height=True):
        write_start = gr.Textbox(label="Start of the text", value="Once upon a time", scale=3)
        write_pieces = gr.Slider(10, 120, value=50, step=10, label="How many pieces", scale=2)
        write_luck = gr.Slider(0.2, 1.5, value=1.0, step=0.1, label="Luck control", info="Low: safer, it repeats more. High: more surprise.", scale=2)
    write_button = gr.Button("Let it write", variant="primary")
    written = gr.Textbox(label="The machine wrote", lines=4, elem_id="story")
    gr.Markdown("The window works only on this computer. Nothing goes to the internet.", elem_id="foot")

    train_button.click(train, [own_text, text_file, start_text, floors, corrections, length], [status, cards, chart, story, what_it_means],
                       concurrency_limit=None, trigger_mode="multiple")      # A second push must also get an answer.
    stop_button.click(stop, None, status, queue=False)
    window.load(look_at_computer, None, [computer_box, floors, corrections, length, status])
    auto_button.click(use_suggestion, None, [floors, corrections, length])
    for setting in (floors, corrections, length):                # A moved slider or a typed number: show the new time.
        setting.change(time_note, [floors, corrections, length], status, queue=False)
    write_button.click(let_it_write, [write_start, write_pieces, write_luck], written)


def open_dashboard():
    """Open the dashboard in a new tab of the browser. Returns the link."""
    state["stop"] = True                                   # If a training runs, stop it first.
    for _ in range(100):
        if not state["running"]:
            break
        time.sleep(0.1)
    state["stop"] = False
    gr.close_all()
    in_browser = "COURSE_NO_BROWSER" not in os.environ          # Only a test sets this.
    _, link, _ = window.launch(inline=False, inbrowser=in_browser, share=False, quiet=True, prevent_thread_lock=True,
                               theme=HAZE, css=CSS, js=LIGHT)
    return link


if __name__ == "__main__":
    window.launch(inbrowser=True, share=False, theme=HAZE, css=CSS, js=LIGHT)

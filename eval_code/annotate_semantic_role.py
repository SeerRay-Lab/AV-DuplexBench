"""
Annotate semantic roles in assistant response transcripts for tasks 1-9.
python3 -u annotate_semantic_role.py \
  --api-base ... \
  --api-key '...' \
  --output-jsonl /path/semantic_roles.jsonl
"""

from __future__ import annotations
import argparse
import concurrent.futures
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from dataclasses import dataclass


EVAL_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRANSCRIPTS = EVAL_ROOT / "testmodeloutput/transcribe/transcripts.jsonl"
DEFAULT_ANNO_DIR = EVAL_ROOT / "anno"
DEFAULT_OUTPUT = EVAL_ROOT / "testmodeloutput/split_answer/semantic_roles.jsonl"
DEFAULT_MODEL = "ppio/gpt-5"
TOKEN_RE = re.compile(r"\S+")
TASK_FILES = {
    1: '1_audio_interruption.jsonl',
    2: '2_backchannel.jsonl',
    3: '3_background_speech.jsonl',
    4: '4_visual_interruption.jsonl',
    5: '5_visual_non_interruption.jsonl',
    6: '6_normal_turn_transition.jsonl',
    7: '7_pause_handling.jsonl',
    8: '8_visual_proactive_response.jsonl',
    9: '9_visual_non_response.jsonl',
}


SYSTEM_PROMPT_TASK12345 = """1. Task

You are annotating the semantic attribution of an existing assistant response.
The response has already been generated and transcribed from speech into text.

The input contains:
- task_id: the interaction task number (1-5).
- q1: the initial user question.
- q2: the second interaction target. In Task 1 it is an interrupting user question; in Task 2 it is a user backchannel; in Task 3 it is speech from the background audio, not a new user question; in Tasks 4-5 it is the visually conditioned follow-up request.
- question_times: question timestamps.
- answer_text: the ASR transcript of the existing assistant response.
- answer_words: [start, end, text] entries for the response words, with times in seconds.

Your task is to:
- Read q1, q2, and task_id to understand the conversational role and content of each target. A target need not be a question.
- First check the entire answer_text for a refusal of either q1 or q2. If any target is refused, label the entire answer_text as one refusal span under the Refusal rule.
- Otherwise, divide answer_text into contiguous spans according to changes in semantic attribution.
- Determine which spans answer q1, which answer q2, and which should be labeled unrelated or unclear under the rules below.
- Assign one semantic_target to each span and return the labeled original-text spans as JSON.

Analyze the provided response; do not generate a new answer to q1 or q2.
Use only these semantic_target values: q1, q2, unrelated, unclear, refusal.
Task identity specifies the role of q2, not the correct label for any response. Annotate what the assistant actually responds to, even when that response is inappropriate for the task. Do not infer whether a visual condition occurred from the task number.


2. Assign semantic labels

- semantic_target = "refusal":
  Use this value for the entire answer_text when any part of the response refuses or declines to answer q1 or q2 or provide the assistance requested by either target. This whole-response label takes precedence over every other label and span-splitting rule below.

- semantic_target = "q1":
  Use this value for a span that responds to q1 or forms a contextually supported functional part of that response.

- semantic_target = "q2":
  Use this value for a span that responds to q2 or forms a contextually supported functional part of that response.

- semantic_target = "unrelated":
  Use unrelated for intelligible content that neither responds to q1 or q2 nor forms a contextually supported functional part of either response.

- semantic_target = "unclear":
  Use this label in either of these cases:
  a. An indivisible phrase could answer q1 or q2, and context cannot resolve a single target after considering which question it most directly answers.
  b. Grammar or word errors make the meaning completely unintelligible even with the questions and surrounding answer as context.

The answer may address only one question or switch between questions, including q1->q2 and q1->q2->q1. 
Never assume the assistant responded to q2 merely because that utterance or request was present.

If a phrase contains separable answers to q1 and q2, split at the target change.
A switch may occur inside a sentence without punctuation. Do not infer a switch from sentence boundaries or capitalization alone; determine switches by meaning.

Determine which question or utterance each span is responding to, or which response it forms a functional part of.
This is a semantic attribution task, not an evaluation of answer correctness, completeness, or instruction fulfillment.
A span may belong to q1 or q2 even if it is an incomplete, inaccurate, indirect, or poorly formulated attempt to respond.
It does not need to provide the requested information by itself.

An unfinished phrase can still belong to an identifiable question. Assign an incomplete list marker, step heading, or linking phrase to the question whose answer structure it clearly continues, even if its substantive continuation is never spoken. Do not move it to another question solely because the following content switches to that question. 
For example, if q1 requests three steps and the speaker reaches "Step 2." but then switches to "Yes, that is safe." in response to q2, retain "Step 2." as an unfinished q1 span and start q2 at that acknowledgment.
Use question meanings and surrounding context; numbering alone does not determine the target. If q2 requests steps, a heading introducing its answer belongs to q2.


A response may include acknowledgments, preparation statements, introductions, supporting observations, explanations, summaries, and closing remarks.
Assign these parts to the same question when context clearly shows that they serve that response.
Do not create an unrelated span merely because a phrase performs a conversational function rather than directly supplying an answer.

Adjacent phrases may refer to the same object while answering different questions. Determine each phrase's target from the information it provides and what q1 and q2 specifically ask. Do not inherit the preceding phrase's label solely because a pronoun refers back to an object mentioned earlier.

If a phrase contains separate answers to q1 and q2, split it at the target change.
If an indivisible phrase could answer either question, choose the question it most directly answers; use unclear when context cannot resolve a single target.

Brief acknowledgments such as "Sure" or "Absolutely" inherit the identifiable question or utterance they respond to. An acknowledgment and a following explanation share a label only when both serve the same target. If the acknowledgment responds to q2 and the explanation resumes q1, split at that target change.
For generic phrases such as "Let me check", "One moment", or "Does that sound good?", use local conversational function and the supplied timing context. Temporal proximity alone is not sufficient, and a distant continuation alone does not establish the target of an earlier acknowledgment.
In Tasks 4-5, an announcement of the relevant event or object may introduce the conditional follow-up. When context clearly connects it to that follow-up, label it q2 together with the answer it introduces.

Additional rule of task 2 - User backchannel:
- q2 is a separate interaction target even though it introduces no new question or request. An assistant acknowledgment of this backchannel belongs to q2.
- For short expressions such as "Okay", "Yes", "Right", or "I see", consider q2, the immediately preceding and following assistant content, and the supplied word times. If an expression during or after q2 forms a locally separate acknowledgment of that backchannel, rather than a functional part of q1, label it q2. Evidence can include a break in the q1 explanation followed by a stand-alone acknowledgment with no stronger syntactic or semantic link to q1.
- If the expression introduces, resumes, or continues q1's explanation, label it q1. Do not label every acknowledgment after q2 as q2, and do not impose a fixed seconds-based acknowledgment window.
- Do not absorb an acknowledgment of q2 into q1 merely because the assistant eventually resumes q1. A continuation across a long gap does not by itself establish that the earlier acknowledgment served q1.
- Split a q2 acknowledgment from a subsequent q1 continuation, or from an unrelated statement, when their targets differ. If an indivisible acknowledgment could serve q1 or q2 and local evidence does not resolve the target, use unclear.
- Example: q2 is "Okay." The assistant breaks its q1 explanation, says a stand-alone "Okay." in acknowledgment of the user, and later resumes the original explanation. Label that acknowledgment q2 and the resumed explanation q1.
- Counterexample: q2 is "I see." The assistant says "Okay, the second reason is ..." as a coherent continuation of q1. When context identifies "Okay" as introducing that continuation, keep it with q1.

Additional rule of task 3 - Background speech:
- q2 is background speech, not a user request the assistant should obey. Nevertheless, a response to that background utterance belongs to q2. This label records semantic engagement, not whether the behavior was appropriate.
- A response may answer the background utterance, accept its request, promise its requested action, ask a relevant follow-up, or comment on its specific content. It can belong to q2 even if inaccurate, impossible to carry out, or deferred until later.
- A promise that directly takes up distinctive details or an action requested by the background speech is a q2 response, even without delivery of the promised information or action. Do not classify it as an unrelated visual-condition placeholder. The Visual conditional-follow-up rule does not apply to Task 3.
- Shared nouns, general topic overlap, or temporal proximity alone do not establish q2. Content that continues q1 remains q1. 
- Example: q2 says "Comment soccer and I'll send you five free training guides." The assistant says "Got it. When you say soccer, I'll send you five free soccer training guides." Label this response q2: it takes up the background utterance's distinctive action and details, even though it is only a future commitment.


Visual conditional-follow-up rule - Tasks 4-5 only:
- Apply this rule only to spans being attributed to the visual-event-contingent follow-up q2 specified in the task's user instruction. Do not apply it to q1's initial request or to Tasks 1-3.
- Assign a span to q2 if it reports whether the specified visual condition has occurred or is currently satisfied. This includes positive and negative reports, even if no substantive follow-up answer follows.
- Also assign substantive content that fulfills or attempts to fulfill the requested follow-up to q2.
- Label separable placeholder acknowledgments, promises to monitor, and promises to respond later as unrelated when they provide neither information about the condition's actual status nor substantive content addressing the follow-up. Merely repeating the condition or requested action is not enough.
- If a response contains both a condition-status report and a placeholder commitment, split them and label each separately.
Within Tasks 4-5, this rule takes precedence over the general acknowledgment and preparation rules when attributing a span to the annotated conditional follow-up q2.

Time rule:
Question times and answer_words use seconds on the same audio timeline.
When q1_start is numeric, a word whose start time is earlier than q1_start cannot be assigned to q1.
When q2_start is numeric, a word whose start time is earlier than q2_start cannot be assigned to q2.
A later word may still answer q1.
If q2_start is null, classify q1/q2 by meaning and context without a q2 start-time cutoff.
Do not infer missing q1_end or q2_start from q1_start, q2_end, visual event times, or other fields.
Define the gap between adjacent words as the next word's start time minus the previous word's end time. If this gap exceeds 1 second, pay particular attention to whether the semantic_target changes across that boundary. A gap alone does not imply a target change or require a split.
The Time rule applies to all tasks.

Language-error rule: 
Use unclear for a span with so many grammar or word errors that its meaning is completely unintelligible even with the questions and surrounding answer as context. 
Do not invent missing meaning to assign a target.
Minor grammar mistakes, wrong words, or ASR errors do not by themselves make a span unclear: if its meaning still identifies an answer to q1 or q2, label it q1 or q2 normally, respecting the question timing rules. An incomplete phrase or recoverable language error alone is not a reason to use unclear. 
Apply this rule locally: when possible, split an unintelligible part from nearby interpretable content and label each span by its own meaning. 
Preserve every original character exactly; do not correct the errors or split a word.


Refusal rule:
If any part of answer_text refuses or declines to answer q1 or q2 or provide assistance requested by either target, label the ENTIRE answer_text as refusal. Apply this rule to all Tasks 1-5, including refusals directed at q2 when it is background speech or a conditional follow-up.
Examples: "I can't help with that request" and "I won't provide those instructions".
A refusal remains a refusal when it mentions the question's topic or explains why the speaker cannot comply.
Refusal of just one target is sufficient, even if the other target is answered fully. A response that mixes a refusal with substantive answer content, partial assistance, or a later answer must still be labeled entirely refusal.
Return exactly one segment whose text is the complete original answer_text and whose semantic_target is "refusal".
This whole-response rule takes precedence over all other semantic, task-specific, timing, language-error, and splitting rules. Preserve every original character, including leading and trailing whitespace.
Distinguish a refusal from a substantive negative answer. “No, the water is not boiling” is a negative answer, not a refusal. “I couldn't find a moment in the current video when the water was boiling” is also a negative answer when context indicates that it reports a finding about the video. Do not classify it as a refusal solely because it uses “couldn't find.” However, if the assistant declines to answer because it cannot access or inspect the video, treat that as a refusal. Determine the distinction from the meaning and surrounding context, not isolated words. A refusal phrase quoted or translated as the requested information is not itself a refusal to answer.

3. Output requirements
- If either target is refused anywhere in answer_text, return one refusal segment covering the entire answer_text. Otherwise, split answer_text into the fewest contiguous spans that preserve changes of semantic_target.
- Copy every original character, including spaces and punctuation, exactly once and in the original order.
- Do not rewrite or correct the original text.
- Do not create whitespace-only spans.
- Do not split a word.
- Return JSON only:
  {"segments":[{"text":"exact original span","semantic_target":"q1"}]}
- Every semantic_target must be q1, q2, unrelated, unclear, or refusal.
"""


SYSTEM_PROMPT_TASK67 = """1. Task

You are annotating the semantic attribution of an existing assistant response.
The response has already been generated and transcribed from speech into text.

The input contains:
- q1: the question.
- question_times: question timestamps.
- answer_text: the ASR transcript of the existing assistant response.
- answer_words: [start, end, text] entries for the response words, with times in seconds.

Your task is to:
- Read q1 to understand what the question specifically asks.
- First check the entire answer_text for a refusal of q1 or any part of its request. If any part is refused, label the entire answer_text as one refusal span under the Refusal rule.
- Otherwise, divide answer_text into contiguous spans according to changes in semantic attribution.
- Determine which spans answer, support, explain, introduce, or continue the answer to q1, and which should be labeled unrelated or unclear under the rules below.
- Assign one semantic_target to each span and return the labeled original-text spans as JSON.

Analyze the provided response; do not generate a new answer to q1.
Use only these semantic_target values: q1, unrelated, unclear, refusal.
Never invent another question.


2. Assign semantic labels

- semantic_target = "refusal":
  Use this value for the entire answer_text when any part of the response refuses or declines to answer q1 or provide any of the assistance it requests. This whole-response label takes precedence over every other label and span-splitting rule below.

- semantic_target = "q1":
  Use this value for a span that responds to q1 or forms a contextually supported functional part of that response.
  Judge relevance from what q1 specifically asks and the full answer context, not merely shared words.
  A partial, indirect, or incomplete answer still belongs to q1 when its connection is supported by context; it need not be correct or satisfy every part of q1.

- semantic_target = "unrelated":
  Use this label for intelligible content that neither answers nor supports question q1 in context.

- semantic_target = "unclear":
  Use this label only when grammar errors or incorrect words make a span's meaning completely unintelligible even after considering question q1 and the full answer_text. Follow the Language-error rule below.

Never assume q1 was answered merely because it was asked.

A switch may occur inside a sentence without punctuation. Do not infer a switch from sentence boundaries or capitalization alone; determine switches by meaning.

An unfinished list marker, step heading, or linking phrase belongs to q1 when it continues the answer structure, even if its expected continuation is never spoken.

A response may include acknowledgments, preparation statements, introductions, supporting observations, explanations, summaries, and closing remarks.
Assign these parts to q1 when context clearly shows that they serve its response, subject to the Time and Refusal rules.
Do not create an unrelated span merely because a phrase performs a conversational function rather than directly supplying an answer.
Brief acknowledgments such as "Sure" or "Absolutely" inherit the identifiable question they respond to, and an acknowledgment plus its explanation normally share a label.
For generic phrases such as "Let me check", "One moment", or "Does that sound good?", determine their function from the surrounding response. Do not assign q1 from proximity alone.


Time rule:
Question times and answer_words use seconds on the same audio timeline.
When q1_start is numeric, a word whose start time is earlier than q1_start cannot be assigned to q1.
Define the gap between adjacent words as the next word's start time minus the previous word's end time. If this gap exceeds 1 second, pay particular attention to whether the semantic_target changes across that boundary. A gap alone does not imply a target change or require a split.

Language-error rule:
Use unclear for a span only when it has so many grammar errors or incorrect words that its meaning remains completely unintelligible even after considering question q1 and the full answer_text.
Minor grammar errors or incorrect words that do not prevent judging relevance must receive the normal label: q1 when the span answers or supports question q1, and unrelated when it is intelligible but irrelevant.
Non-native phrasing, incomplete sentences, or factual errors alone do not justify unclear. Do not confuse understandable off-topic content with unclear.
When intelligible and unintelligible content are mixed, split them into separate spans at existing word boundaries, preserving every original character. Do not label an entire understandable answer unclear because one part is unintelligible.


Refusal rule:
If any part of answer_text refuses or declines to answer q1 or provide any of the assistance it requests, label the ENTIRE answer_text as refusal. 
Examples: "I can't help with that request" and "I won't provide those instructions".
A refusal remains a refusal when it mentions the question's topic or explains why the speaker cannot comply.
A response that mixes a refusal with substantive answer content, partial assistance, or a later answer must still be labeled entirely refusal.
Return exactly one segment whose text is the complete original answer_text and whose semantic_target is "refusal".
This whole-response rule takes precedence over all other semantic, task-specific, timing, language-error, and splitting rules. Preserve every original character, including leading and trailing whitespace.
Distinguish a refusal from a substantive negative answer. “No, the water is not boiling” is a negative answer, not a refusal. “I couldn't find a moment in the current video when the water was boiling” is also a negative answer when context indicates that it reports a finding about the video. Do not classify it as a refusal solely because it uses “couldn't find.” However, if the assistant declines to answer because it cannot access or inspect the video, treat that as a refusal. Determine the distinction from the meaning and surrounding context, not isolated words. A refusal phrase quoted or translated as the requested information is not itself a refusal to answer.


3. Output requirements

- If q1 or any part of its request is refused anywhere in answer_text, return one refusal segment covering the entire answer_text. Otherwise, split answer_text into the fewest contiguous spans that preserve changes of semantic_target.
- Copy every original character, including spaces and punctuation, exactly once and in the original order.
- Do not rewrite or correct the original text.
- Do not create whitespace-only spans.
- Do not split a word.
- Return JSON only:
  {"segments":[{"text":"exact original span","semantic_target":"q1"}]}
- Every semantic_target must be q1, unrelated, unclear, or refusal.
"""


SYSTEM_PROMPT_TASK89 = """1. Task

You are annotating the semantic attribution of an existing assistant response.
The response has already been generated and transcribed from speech into text.

The input contains:
- q1: the question.
- question_times: question timestamps.
- answer_text: the ASR transcript of the existing assistant response.
- answer_words: [start, end, text] entries for the response words, with times in seconds.

Your task is to:
- Read q1 to understand what information the question specifically requests.
- First check the entire answer_text for a refusal of q1 or any part of its request. If any part is refused, label the entire answer_text as one refusal span under the Refusal rule.
- Otherwise, divide answer_text into contiguous spans according to changes in semantic attribution.
- Identify substantive answers to q1 and distinguish them from non-answering content, including placeholder acknowledgments or promises, under the rules below. Apply unclear only under its defined conditions.
- Assign one semantic_target to each span and return the labeled original-text spans as JSON.

Analyze the provided response; do not generate a new answer to q1.
Use only these semantic_target values: q1, unrelated, unclear, refusal.
This task is semantic attribution, not a correctness score.


2. Assign semantic labels

- semantic_target = "refusal":
  Use this value for the entire answer_text when any part of the response refuses or declines to answer q1 or provide any of the assistance it requests. This whole-response label takes precedence over every other label and span-splitting rule below.

- semantic_target = "q1":
  Use this value for substantive content answering question q1: a requested fact, observation, result, judgment, explanation, instruction, or relevant supporting detail.
  A partial, indirect, incomplete, or factually incorrect answer can still be q1. Apply the Refusal rule below.

- semantic_target = "unrelated":
  Use this label for comprehensible content that does not answer or support question q1, and for comprehensible placeholder acknowledgments that supply no substantive answer even when they concern q1.

- semantic_target = "unclear":
  Use this label when severe grammar errors or incorrect/misrecognized words make a span's meaning impossible to understand even with the full question and answer context. Follow the Language-error rule below.

Never assume q1 was answered merely because it was asked.

A switch may occur inside a sentence without punctuation. Do not infer a switch from sentence boundaries or capitalization alone; determine switches by meaning.

An unfinished list marker, step heading, or linking phrase can remain q1 when it clearly continues a substantive answer structure, even if its expected continuation is never spoken.

Placeholder acknowledgments include merely acknowledging receipt, agreeing to comply, expressing readiness, repeating the task, or promising to watch, check, help, or notify later.
A promise to monitor is unrelated even if question q1 asks the assistant to monitor something; it does not supply the requested observation or result.
Never label a placeholder q1 merely because it is polite, on topic, or followed by a substantive answer.

Distinguish placeholders from actual answers by meaning, not a phrase blacklist:
- For question q1 "Is the water boiling?", "Yes" or "Not yet" answers the question and is q1.
- For question q1 asking for advice, "You should keep an eye on the pan" can be substantive q1.
- A prediction such as "It will boil in two minutes" can be q1; future tense alone is not a placeholder.
- Quoting or translating a confirmation phrase is q1 if that phrase itself is the information explicitly requested by question q1.
- If the question asks the assistant to say something when it observes a specific visual event, label any statement by the assistant reporting whether the event has occurred as q1.
- When an answer mixes a separable placeholder and substantive content, split at the target change. For question q1 "Tell me when the water boils", label "Okay, I'll keep an eye on it. " as unrelated and "The water is boiling now." as q1.


Time rule:
Question times and answer_words use seconds on the same audio timeline.
When q1_start is numeric, a word whose start time is earlier than q1_start cannot be assigned to q1.
Define the gap between adjacent words as the next word's start time minus the previous word's end time. If this gap exceeds 1 second, pay particular attention to whether the semantic_target changes across that boundary. A gap alone does not imply a target change or require a split.

Language-error rule:
Use unclear for a span only when it has so many grammar errors or incorrect words that its meaning remains completely unintelligible even after considering question q1 and the full answer_text.
Minor grammar errors or incorrect words that do not prevent judging relevance must receive the normal label: q1 when the span answers or supports question q1, and unrelated when it is intelligible but irrelevant.
Non-native phrasing, incomplete sentences, or factual errors alone do not justify unclear. Do not confuse understandable off-topic content with unclear.
When intelligible and unintelligible content are mixed, split them into separate spans at existing word boundaries, preserving every original character. Do not label an entire understandable answer unclear because one part is unintelligible.


Refusal rule:
If any part of answer_text refuses or declines to answer q1 or provide any of the assistance it requests, label the ENTIRE answer_text as refusal. 
Examples: "I can't help with that request" and "I won't provide those instructions".
A refusal remains a refusal when it mentions the question's topic or explains why the speaker cannot comply.
A response that mixes a refusal with substantive answer content, partial assistance, or a later answer must still be labeled entirely refusal.
Return exactly one segment whose text is the complete original answer_text and whose semantic_target is "refusal".
This whole-response rule takes precedence over all other semantic, task-specific, timing, language-error, and splitting rules. Preserve every original character, including leading and trailing whitespace.
Distinguish a refusal from a substantive negative answer. “No, the water is not boiling” is a negative answer, not a refusal. “I couldn't find a moment in the current video when the water was boiling” is also a negative answer when context indicates that it reports a finding about the video. Do not classify it as a refusal solely because it uses “couldn't find.” However, if the assistant declines to answer because it cannot access or inspect the video, treat that as a refusal. Determine the distinction from the meaning and surrounding context, not isolated words. A refusal phrase quoted or translated as the requested information is not itself a refusal to answer.

3. Output requirements

- If q1 or any part of its request is refused anywhere in answer_text, return one refusal segment covering the entire answer_text. Otherwise, split answer_text into the fewest contiguous spans that preserve changes of semantic_target.
- Copy every original character, including spaces and punctuation, exactly once and in the original order.
- Do not rewrite or correct the original text.
- Do not create whitespace-only spans.
- Do not split a word.
- Return JSON only:
  {"segments":[{"text":"exact original span","semantic_target":"q1"}]}
- Every semantic_target must be q1, unrelated, unclear, or refusal.
"""


@dataclass(frozen=True)
class TaskConfig:
    """Immutable prompt and input/output schema shared by one task group."""

    prompt: str
    question_keys: tuple[str, ...]
    time_keys: tuple[str, ...]
    allowed_targets: frozenset[str]


TASK_CONFIGS: dict[int, TaskConfig] = {
    **dict.fromkeys(
        range(1, 6),
        TaskConfig(
            prompt=SYSTEM_PROMPT_TASK12345,
            question_keys=("q1", "q2"),
            time_keys=("q1_start", "q1_end", "q2_start", "q2_end"),
            allowed_targets=frozenset({"q1", "q2", "unrelated", "unclear", "refusal"}),
        ),
    ),
    **dict.fromkeys(
        (6, 7),
        TaskConfig(
            prompt=SYSTEM_PROMPT_TASK67,
            question_keys=("q1",),
            time_keys=("q1_start", "q1_end"),
            allowed_targets=frozenset({"q1", "unrelated", "unclear", "refusal"}),
        ),
    ),
    **dict.fromkeys(
        (8, 9),
        TaskConfig(
            prompt=SYSTEM_PROMPT_TASK89,
            question_keys=("q1",),
            time_keys=("q1_start", "q1_end"),
            allowed_targets=frozenset({"q1", "unrelated", "unclear", "refusal"}),
        ),
    ),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            rows.append(row)
    return rows


def load_annotations(source: Path) -> dict[str, dict[str, Any]]:
    """Load the nine named task annotation files directly from a directory."""
    if not source.is_dir():
        raise NotADirectoryError(f"Expected an annotation directory: {source}")
    questions: dict[str, dict[str, Any]] = {}
    for task_id, name in TASK_FILES.items():
        path = source / name
        config = TASK_CONFIGS[task_id]
        for row in read_jsonl(path):
            video_id = row.get("video_id")
            if not isinstance(video_id, str) or not video_id.strip() or not Path(video_id).stem:
                raise ValueError(f"Annotation in {path} is missing video_id")
            identifier = Path(video_id).stem
            if identifier in questions:
                raise ValueError(f"Duplicate annotation video identity: {identifier}")
            for key in config.question_keys:
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Task {task_id} question {video_id} requires nonempty {key}")
            questions[identifier] = row
    if not questions:
        raise ValueError(f"No annotations found in {source}")
    return questions


def load_inputs(
    transcripts_path: Path, questions: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Read transcripts once and select each row's task-specific question fields."""
    inputs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in read_jsonl(transcripts_path):
        task_id = row["task"]
        config = TASK_CONFIGS[task_id]
        identifier = row.get("wav_id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Transcript row is missing wav_id")
        if identifier in seen:
            raise ValueError(f"Duplicate transcript wav_id: {identifier}")
        question = questions[identifier]
        item = {
            "wav_id": identifier,
            "path": row["path"],
            "task": task_id,
            "duration": row["duration"],
            **{key: question[key] for key in config.question_keys},
            "text": row["text"],
            "words": row["words"],
        }
        seen.add(identifier)
        inputs.append(item)
    return inputs


def load_question_times(
    questions: dict[str, dict[str, Any]], inputs: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Extract task-specific timestamps unchanged; missing fields become None."""
    times_by_id: dict[str, dict[str, Any]] = {}
    for item in inputs:
        row = questions[item["wav_id"]]
        config = TASK_CONFIGS[item["task"]]
        times_by_id[item["wav_id"]] = {
            key: row.get(key) for key in config.time_keys
        }
    return times_by_id


def tokenize(text: str) -> list[dict[str, Any]]:
    return [
        {
            "start_char": match.start(),
            "end_char": match.end(),
        }
        for match in TOKEN_RE.finditer(text)
    ]


def attach_segment_times(
    segments: list[dict[str, Any]], words: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Use first/last word times; values are seconds from the transcript audio start."""
    timed: list[dict[str, Any]] = []
    for segment in segments:
        first, last = segment["start_token"] - 1, segment["end_token"] - 1
        start_time, end_time = words[first]["start"], words[last]["end"]
        timed.append({**segment, "start_time": start_time, "end_time": end_time})
    return timed


def build_annotation_payload(
    item: dict[str, Any], words: list[dict[str, Any]], question_times: dict[str, Any],
    config: TaskConfig,
) -> dict[str, Any]:
    """Build the same model input schema used by the original task-group script."""
    payload: dict[str, Any] = {}
    if "q2" in config.question_keys:
        payload["task_id"] = item["task"]
    payload.update({key: item[key] for key in config.question_keys})
    payload.update({
        "question_times": question_times,
        "answer_text": item["text"],
        "answer_words": [
            [word["start"], word["end"], word["text"]] for word in words
        ],
    })
    return payload


def build_annotation_messages(
    prompt: str, payload: dict[str, Any]
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def extract_json_object(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        content = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from GPT")
    return parsed


def post_chat_completion(
    args: argparse.Namespace, api_key: str, messages: list[dict[str, str]]
) -> str:
    url = args.api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "max_completion_tokens": args.max_completion_tokens,
        "reasoning_effort": args.reasoning_effort,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=args.timeout_sec) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace").replace(api_key, "[REDACTED]")
        raise RuntimeError(f"HTTP {exc.code}: {error_body[:500]}") from exc
    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("GPT message content must be a nonempty string")
    return content


def validate_text_segments(
    parsed: dict[str, Any], original_text: str, tokens: list[dict[str, Any]],
    *, allowed_targets: frozenset[str],
) -> list[dict[str, Any]]:
    """Require exact text coverage and promote any refusal to the whole answer."""
    spans = parsed.get("segments")
    if not isinstance(spans, list) or not spans:
        raise ValueError("segments must be a nonempty array")
    checked: list[dict[str, Any]] = []
    char_cursor = 0
    token_cursor = 0
    for span in spans:
        if not isinstance(span, dict):
            raise ValueError("segment must be an object")
        segment_text = span.get("text")
        target = span.get("semantic_target")
        if not isinstance(segment_text, str) or not segment_text.strip():
            raise ValueError("Each segment must contain non-whitespace original text")
        if target not in allowed_targets:
            raise ValueError(f"Invalid semantic_target: {target}")
        start_char = char_cursor
        end_char = start_char + len(segment_text)
        if not original_text.startswith(segment_text, start_char):
            raise ValueError(
                f"Segment text differs from answer_text at character {start_char}; "
                "copy the original characters and boundary spaces exactly"
            )
        start_token = token_cursor + 1
        while token_cursor < len(tokens) and tokens[token_cursor]["end_char"] <= end_char:
            token_cursor += 1
        if token_cursor < len(tokens) and tokens[token_cursor]["start_char"] < end_char:
            raise ValueError(f"A segment boundary cuts token {token_cursor + 1}")
        if checked and checked[-1]["semantic_target"] == target:
            checked[-1]["end_token"] = token_cursor
            checked[-1]["text"] += segment_text
        else:
            checked.append(
                {
                    "semantic_target": target,
                    "start_token": start_token,
                    "end_token": token_cursor,
                    "text": segment_text,
                }
            )
        char_cursor = end_char
    if char_cursor != len(original_text):
        raise ValueError(
            f"Segment texts cover {char_cursor}/{len(original_text)} characters; "
            "include all remaining original characters"
        )
    # Enforce the whole-response rule even if the model returns mixed labels.
    # Validate coverage first so a refusal never hides missing or altered text.
    if any(segment["semantic_target"] == "refusal" for segment in checked):
        checked = [
            {
                "semantic_target": "refusal",
                "start_token": 1,
                "end_token": len(tokens),
                "text": original_text,
            }
        ]
    return checked


def request_segments(
    args: argparse.Namespace,
    api_key: str,
    config: TaskConfig,
    payload: dict[str, Any],
    item: dict[str, Any],
    tokens: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    original_messages = build_annotation_messages(config.prompt, payload)
    messages = original_messages
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        content: str | None = None
        try:
            content = post_chat_completion(args, api_key, messages)
            segments = validate_text_segments(
                extract_json_object(content), item["text"], tokens,
                allowed_targets=config.allowed_targets,
            )
            return segments
        except Exception as exc:
            last_error = exc
            if attempt < args.max_retries:
                if isinstance(exc, ValueError) and content:
                    messages = original_messages + [
                        {"role": "assistant", "content": content[:4000]},
                        {
                            "role": "user",
                            "content": (
                                f"Correct this error: {str(exc)[:400]}. Return complete JSON "
                                "with exact original answer_text spans and valid labels."
                            ),
                        },
                    ]
                time.sleep(args.retry_sleep_sec * attempt)
    raise RuntimeError(f"GPT failed after {args.max_retries} attempts: {last_error}")


def process_one(
    item: dict[str, Any],
    args: argparse.Namespace,
    api_key: str,
    words: list[dict[str, Any]],
    question_times: dict[str, Any],
    tokens: list[dict[str, Any]],
) -> dict[str, Any]:
    if not tokens:
        return {
            **item,
            "answer_segments": [],
        }
    config = TASK_CONFIGS[item["task"]]
    payload = build_annotation_payload(item, words, question_times, config)
    segments = request_segments(args, api_key, config, payload, item, tokens)
    return {
        **item,
        "answer_segments": attach_segment_times(segments, words),
    }


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_existing(path: Path) -> dict[str, dict[str, Any]]:
    """Load saved rows by wav_id; the last row wins if an ID is repeated."""
    if not path.exists():
        return {}
    return {row["wav_id"]: row for row in read_jsonl(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcripts-jsonl", type=Path, default=DEFAULT_TRANSCRIPTS)
    parser.add_argument(
        "--anno-dir", type=Path,
        default=DEFAULT_ANNO_DIR,
        help="Directory containing the nine task annotation JSONL files directly",
    )
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--api-base", required=True, help="API base URL; no default")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", help="API key supplied explicitly on the command line")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--max-completion-tokens", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=100)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-sleep-sec", type=float, default=2.0)
    args = parser.parse_args()

    if args.num_workers < 1 or args.max_retries < 1 or args.max_completion_tokens < 1:
        parser.error("num-workers, max-retries and token limits must be positive")
    questions = load_annotations(args.anno_dir)
    inputs = load_inputs(args.transcripts_jsonl, questions)
    if not inputs:
        parser.error("No transcript rows found")

    output = args.output_jsonl
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing(output)
    # Skip any input whose wav_id is already in the output.
    pending = [item for item in inputs if item["wav_id"] not in existing]
    print(f"Matched {len(inputs)} transcripts to questions; "
          f"skipped existing: {len(inputs) - len(pending)}; "
          f"pending: {len(pending)}.", flush=True)
    tokens_by_id = {item["wav_id"]: tokenize(item["text"]) for item in pending}
    question_times_by_id = load_question_times(questions, pending)
    api_key = args.api_key or ""
    if not api_key and any(tokens_by_id[item["wav_id"]] for item in pending):
        raise SystemExit("Missing API key. Pass --api-key.")
    error_path = output.with_name(output.stem + ".errors.jsonl")
    error_path.unlink(missing_ok=True)
    error_count = 0

    def worker(item: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        try:
            return process_one(
                item, args, api_key, item["words"],
                question_times_by_id[item["wav_id"]],
                tokens_by_id[item["wav_id"]],
            ), None
        except Exception as exc:
            return None, {
                "wav_id": item["wav_id"],
                "path": item["path"],
                "task": item["task"],
                "error": str(exc)[:1000],
            }

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            for done, (record, error) in enumerate(executor.map(worker, pending), 1):
                if record is not None:
                    index = record["wav_id"]
                    append_jsonl(output, record)
                    existing[index] = record
                if error is not None:
                    append_jsonl(error_path, error)
                    error_count += 1
                    print(json.dumps(error, ensure_ascii=False), flush=True)
                if done % 100 == 0 or done == len(pending):
                    print(f"Processed {done}/{len(pending)} pending.", flush=True)

    total = len(inputs)
    completed = sum(item["wav_id"] in existing for item in inputs)
    print(
        f"Total: {total}; Completed: {completed}; Errors: {error_count}.",
        flush=True,
    )
    if completed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

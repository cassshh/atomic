import type {
	ClassifierAnswer,
	ClassifierContext,
	ClassifierFunction,
	ClassifierOptions,
	ClassifierQuestion,
	ImageContent,
} from "../types.ts";
import { isRecord } from "./classifier-shared.ts";
import { base64Data, classifySystemOne, type SystemOneTransport } from "./system-one-shared.ts";

const LABEL = "Gemini Decisions";

/**
 * Gemini's yes/no criteria name their descriptions; System One's are `true` and `false`. Criteria
 * are optional for a yes/no question, so a question that describes neither answer sends none.
 */
function wireQuestion(question: unknown): unknown {
	if (!isRecord(question) || question.type !== "noul" || !isRecord(question.criteria)) return question;
	const { criteria, ...rest } = question;
	const { true: yes, false: no } = criteria;
	const described = {
		...(typeof yes === "string" && yes ? { true_description: yes } : {}),
		...(typeof no === "string" && no ? { false_description: no } : {}),
	};
	return Object.keys(described).length > 0 ? { ...rest, criteria: described } : rest;
}

/** The shared input: the state as text, followed by any images as content blocks. */
function wireInput(state: unknown, images: ImageContent[] | undefined): unknown {
	const text = typeof state === "string" ? state : JSON.stringify(state);
	if (!images?.length) return text;
	return [
		{ type: "text", text },
		...images.map((image) => ({
			type: "image",
			data: base64Data(image),
			mime_type: image.mimeType,
		})),
	];
}

function tokens(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

/**
 * Gemini Decisions (`gemini-decision-1`) on the Gemini Developer API:
 * `POST {base}/decisions` with `{ model, input, questions }`, keyed by `x-goog-api-key`.
 * It speaks System One's question and answer shapes (`noul`, `choice`, `score`, keyed by question
 * ID), so only the envelope differs: the state goes in `input` as text or content blocks, and usage
 * is reported as `total_input_tokens`/`total_output_tokens`. Question IDs must match
 * `[A-Za-z0-9_-]{1,64}`.
 * https://aistudio.google.com/docs/decisions-api
 */
const transport: SystemOneTransport = {
	api: "google-decisions",
	label: LABEL,
	detectCompat: () => ({ imageInput: "images", sendImageOptInHeader: false }),
	url: (model) => new URL("decisions", `${model.baseUrl.replace(/\/+$/u, "")}/`),
	ownsImages: true,
	authHeaders: (apiKey) => ({ "x-goog-api-key": apiKey }),
	payload: (model, request, images) => ({
		model: model.id,
		input: wireInput(request.state, images),
		questions: Object.fromEntries(Object.entries(request.questions).map(([id, q]) => [id, wireQuestion(q)])),
	}),
	output: (body) => {
		if (!isRecord(body)) throw new Error(`${LABEL} returned an unexpected response`);
		const usage = isRecord(body.usage) ? body.usage : undefined;
		return {
			answers: body.answers,
			usage: usage && {
				input_tokens: tokens(usage.total_input_tokens),
				output_tokens: tokens(usage.total_output_tokens),
			},
		};
	},
};

/** Gemini's rule for a question ID. */
const QUESTION_ID = /^[A-Za-z0-9_-]{1,64}$/u;

/**
 * Gemini's rule for a choice option key: 1 to 128 characters, at most 512 bytes, no edge spaces, and
 * no control characters or spaces other than the ASCII space anywhere.
 */
function validOption(key: string): boolean {
	return (
		key.length >= 1 &&
		key.length <= 128 &&
		new TextEncoder().encode(key).length <= 512 &&
		key === key.trim() &&
		!/\p{Cc}|[^\S ]/u.test(key)
	);
}

/** Stand-in names that keep their order when Gemini sorts them, as it does option keys. */
function standIn(prefix: string, index: number): string {
	return `${prefix}${String(index).padStart(3, "0")}`;
}

/**
 * Questions with every ID and option key Gemini accepts, and the way back to the caller's names. A
 * schema property such as `review.status` becomes a question ID, so names Gemini refuses are sent
 * as stand-ins, and the answers and any error are returned under the caller's own names.
 */
function wireNames(questions: Record<string, ClassifierQuestion>) {
	const ids = Object.keys(questions);
	const renameIds = ids.some((id) => !QUESTION_ID.test(id));
	const wireId = new Map(ids.map((id, index) => [id, renameIds ? standIn("q", index) : id]));
	/** Per question with renamed options: the option each stand-in stands for. */
	const options = new Map<string, Map<string, string>>();
	const wire: Array<[string, ClassifierQuestion]> = [];
	for (const [id, question] of Object.entries(questions)) {
		let sent = question;
		if (question.type === "choice") {
			const keys = Object.keys(question.criteria);
			if (keys.some((key) => !validOption(key))) {
				options.set(id, new Map(keys.map((key, index) => [standIn("o", index), key])));
				sent = {
					...question,
					// A stand-in carries its option's own name, so a label-only option keeps its meaning.
					criteria: Object.fromEntries(
						keys.map((key, index) => {
							const description = question.criteria[key]!;
							return [standIn("o", index), description ? `${key.trim()}: ${description}` : key.trim()];
						}),
					),
				};
			}
		}
		wire.push([wireId.get(id)!, sent]);
	}
	const renamed = renameIds || options.size > 0;
	const restore = (answers: Record<string, ClassifierAnswer>): Record<string, ClassifierAnswer> =>
		Object.fromEntries(
			ids.flatMap((id) => {
				// Own answers only: a failed request answers nothing, and `constructor` is no answer.
				const name = wireId.get(id)!;
				const answer = Object.hasOwn(answers, name) ? answers[name] : undefined;
				if (!answer) return [];
				const back = options.get(id);
				if (answer.type !== "choice" || !back) return [[id, answer]];
				return [
					[
						id,
						{
							...answer,
							choice: back.get(answer.choice) ?? answer.choice,
							probabilities: Object.fromEntries(
								Object.entries(answer.probabilities).map(([name, p]) => [back.get(name) ?? name, p]),
							),
						},
					],
				];
			}),
		);
	// Wire IDs are free of pattern syntax: each is a stand-in or matches QUESTION_ID.
	const sentIds = new Map(ids.map((id) => [wireId.get(id)!, id]));
	const sentName = new RegExp(`(?<![\\w-])(${[...sentIds.keys()].join("|")})(?:\\.(o\\d{3,}))?(?![\\w-])`, "gu");
	/** An error message with the stand-ins it names, as `q000` or `q000.o001`, put back. */
	const describe = (message: string): string =>
		message.replace(sentName, (match: string, name: string, option: string | undefined) => {
			const id = sentIds.get(name)!;
			const key = option === undefined ? undefined : options.get(id)?.get(option);
			if (key !== undefined) return `${id}.${key}`;
			if (!renameIds) return match;
			return option === undefined ? id : `${id}.${option}`;
		});
	// Built from entries so an ID such as `__proto__` stays a question instead of setting the prototype.
	return { renamed, wire: Object.fromEntries(wire) as Record<string, ClassifierQuestion>, restore, describe };
}

/** Gemini Decisions classification with public `bool` values mapped to wire-level `noul`. */
export const classify: ClassifierFunction<ClassifierOptions> = async (model, context, options) => {
	const names = wireNames(context.questions);
	if (!names.renamed) return classifySystemOne(transport, model, context, options);
	const sent: ClassifierContext = { ...context, questions: names.wire };
	const result = await classifySystemOne(transport, model, sent, options);
	return {
		...result,
		answers: names.restore(result.answers),
		...(result.errorMessage === undefined ? {} : { errorMessage: names.describe(result.errorMessage) }),
	};
};

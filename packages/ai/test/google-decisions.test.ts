import assert from "node:assert/strict";
import { describe, it, vi } from "vitest";
import { classify } from "../src/api/google-decisions.ts";
import type { ClassifierContext, ClassifierModel, ImageContent } from "../src/types.js";

const png: ImageContent = { type: "image", data: "data:image/png;base64,iVBORw0KGgo=", mimeType: "image/png" };

const model: ClassifierModel<"google-decisions"> = {
	type: "classifier",
	id: "gemini-decision-1",
	name: "Gemini Decision 1",
	api: "google-decisions",
	provider: "google-decisions",
	baseUrl: "https://generativelanguage.googleapis.com/v1beta",
	input: ["text", "image"],
	cost: { input: 0.1, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 262144,
};

const context: ClassifierContext = {
	state: { text: "The deployment succeeded, thank you." },
	questions: {
		category: {
			type: "choice",
			instructions: "Classify the message",
			criteria: { success: "Successful", failure: "" },
		},
		satisfaction: {
			type: "score",
			instructions: "Score satisfaction",
			criteria: ["low", "neutral", "high"],
		},
		approved: {
			type: "bool",
			instructions: "Does the user approve?",
			criteria: { true: "Approval", false: "No approval" },
		},
	},
};

const wireAnswers = {
	category: {
		type: "choice",
		choice: "success",
		probabilities: { success: 0.9, failure: 0.1 },
		confidence: 0.9,
	},
	satisfaction: {
		type: "score",
		score: 1.8,
		legend: { "0": "low", "1": "neutral", "2": "high" },
		probabilities: { "0": 0.05, "1": 0.1, "2": 0.85 },
		confidence: 0.85,
	},
	approved: { type: "noul", noul: 0.95, confidence: 0.95 },
};

interface Captured {
	url: string;
	headers: Headers;
	body: Record<string, unknown>;
}

function capturingFetch(response: () => Response) {
	const requests: Captured[] = [];
	const fetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
		requests.push({
			url: String(input),
			headers: new Headers(init?.headers),
			body: JSON.parse(String(init?.body)) as Record<string, unknown>,
		});
		return response();
	});
	return { fetch, requests };
}

const ok = () =>
	Response.json({
		answers: wireAnswers,
		usage: {
			total_input_tokens: 120,
			input_tokens_by_modality: [{ modality: "text", tokens: 120 }],
			total_output_tokens: 0,
			total_tokens: 120,
		},
	});

describe("Gemini Decisions", () => {
	it("posts the Gemini envelope with the key in x-goog-api-key", async () => {
		const { fetch, requests } = capturingFetch(ok);

		const result = await classify(model, context, { apiKey: "secret", fetch });

		assert.equal(result.stopReason, "stop");
		assert.equal(requests.length, 1);
		const [request] = requests;
		assert.equal(request?.url, "https://generativelanguage.googleapis.com/v1beta/decisions");
		assert.equal(request?.headers.get("x-goog-api-key"), "secret");
		assert.equal(request?.headers.get("authorization"), null);
		assert.deepEqual(request?.body, {
			model: "gemini-decision-1",
			input: JSON.stringify(context.state),
			questions: {
				category: {
					type: "choice",
					instructions: "Classify the message",
					criteria: { success: "Successful", failure: "" },
				},
				satisfaction: {
					type: "score",
					instructions: "Score satisfaction",
					criteria: ["low", "neutral", "high"],
				},
				approved: {
					type: "noul",
					instructions: "Does the user approve?",
					criteria: { true_description: "Approval", false_description: "No approval" },
				},
			},
		});
	});

	it("maps noul, choice and score answers and reads Gemini usage", async () => {
		const { fetch } = capturingFetch(ok);

		const result = await classify(model, context, { apiKey: "secret", fetch });

		assert.deepEqual(result.answers, {
			category: {
				type: "choice",
				choice: "success",
				probabilities: { success: 0.9, failure: 0.1 },
				confidence: 0.9,
			},
			satisfaction: { type: "score", score: 1.8, confidence: 0.85 },
			approved: { type: "bool", probability: 0.95 },
		});
		assert.equal(result.usage?.input, 120);
		assert.equal(result.usage?.output, 0);
		assert.equal(result.usage?.totalTokens, 120);
		// 120 input tokens at $0.10 per 1M.
		assert.equal(result.usage?.cost.total.toFixed(9), "0.000012000");
	});

	it("sends a string state as is and no criteria for a yes/no question that describes neither answer", async () => {
		const { fetch, requests } = capturingFetch(() =>
			Response.json({ answers: { done: { type: "noul", noul: 0.2, confidence: 0.8 } } }),
		);

		const result = await classify(
			model,
			{
				state: "Order arrived with a cracked lid." as unknown as ClassifierContext["state"],
				questions: { done: { type: "bool", instructions: "Is it damaged?", criteria: { true: "", false: "" } } },
			},
			{ apiKey: "secret", fetch },
		);

		assert.equal(result.stopReason, "stop");
		assert.equal(requests[0]?.body.input, "Order arrived with a cracked lid.");
		assert.deepEqual(requests[0]?.body.questions, {
			done: { type: "noul", instructions: "Is it damaged?" },
		});
	});

	it("sends images as content blocks after the state", async () => {
		const { fetch, requests } = capturingFetch(ok);

		await classify(model, { ...context, images: [png] }, { apiKey: "secret", fetch });

		assert.deepEqual(requests[0]?.body.input, [
			{ type: "text", text: JSON.stringify(context.state) },
			{ type: "image", data: "iVBORw0KGgo=", mime_type: "image/png" },
		]);
		assert.equal(requests[0]?.headers.get("typesafe-danger-zone-images"), null);
	});

	it("reports a safety refusal as an error with its status", async () => {
		const { fetch } = capturingFetch(() =>
			Response.json({ error: { code: "safety", message: "Input was blocked for safety." } }, { status: 400 }),
		);

		const result = await classify(model, context, { apiKey: "secret", fetch, maxRetries: 0 });

		assert.equal(result.stopReason, "error");
		assert.deepEqual(result.answers, {});
		assert.ok(result.errorMessage?.includes("400"), result.errorMessage);
	});

	it("rejects an answer for a choice the question does not offer", async () => {
		const { fetch } = capturingFetch(() =>
			Response.json({ answers: { ...wireAnswers, category: { ...wireAnswers.category, choice: "other" } } }),
		);

		const result = await classify(model, context, { apiKey: "secret", fetch });

		assert.equal(result.stopReason, "error");
	});

	it("sends names Gemini refuses as stand-ins and answers under the caller's names", async () => {
		const long = "a".repeat(65);
		const { fetch, requests } = capturingFetch(() =>
			Response.json({
				answers: {
					q000: {
						type: "choice",
						choice: "o001",
						probabilities: { o000: 0.2, o001: 0.8 },
						confidence: 0.8,
					},
					q001: { type: "noul", noul: 0.3, confidence: 0.7 },
				},
			}),
		);

		const result = await classify(
			model,
			{
				state: { text: "Looks good to me" },
				questions: {
					"review.status": {
						type: "choice",
						instructions: "Status",
						criteria: { " pending": "Waiting", approved: "Approved" },
					},
					[long]: { type: "bool", instructions: "Merged?", criteria: { true: "", false: "" } },
				},
			},
			{ apiKey: "secret", fetch },
		);

		assert.deepEqual(requests[0]?.body.questions, {
			q000: {
				type: "choice",
				instructions: "Status",
				criteria: { o000: "pending: Waiting", o001: "approved: Approved" },
			},
			q001: { type: "noul", instructions: "Merged?" },
		});
		assert.equal(result.stopReason, "stop");
		assert.deepEqual(result.answers, {
			"review.status": {
				type: "choice",
				choice: "approved",
				probabilities: { " pending": 0.2, approved: 0.8 },
				confidence: 0.8,
			},
			[long]: { type: "bool", probability: 0.3 },
		});
	});

	it("keeps a label-only option's name, and a __proto__ question, when options are renamed", async () => {
		const { fetch, requests } = capturingFetch(() =>
			Response.json({
				// From entries, as JSON.parse makes it: a literal `__proto__:` would set the prototype.
				answers: Object.fromEntries([
					["__proto__", { type: "noul", noul: 0.4, confidence: 0.6 }],
					["status", { type: "choice", choice: "o000", probabilities: { o000: 0.9, o001: 0.1 }, confidence: 0.9 }],
				]),
			}),
		);
		const questions = Object.fromEntries([
			["__proto__", { type: "bool", instructions: "Odd name?", criteria: { true: "", false: "" } }],
			["status", { type: "choice", instructions: "Status", criteria: { " open": "", closed: "" } }],
		]) as ClassifierContext["questions"];

		const result = await classify(model, { state: { text: "x" }, questions }, { apiKey: "secret", fetch });

		const sent = requests[0]?.body.questions as Record<string, unknown>;
		assert.deepEqual(Object.keys(sent), ["__proto__", "status"]);
		assert.deepEqual(sent.status, {
			type: "choice",
			instructions: "Status",
			criteria: { o000: "open", o001: "closed" },
		});
		assert.equal(result.stopReason, "stop");
		assert.deepEqual(Object.keys(result.answers), ["__proto__", "status"]);
		const status = result.answers.status;
		assert.equal(status?.type === "choice" ? status.choice : undefined, " open");
	});

	it("answers nothing for a renamed request that failed, whatever its question IDs", async () => {
		const { fetch } = capturingFetch(() => Response.json({ error: { code: "safety" } }, { status: 400 }));
		const questions = Object.fromEntries([
			["constructor", { type: "bool", instructions: "x", criteria: { true: "", false: "" } }],
			["toString", { type: "choice", instructions: "y", criteria: { " a": "", b: "" } }],
		]) as ClassifierContext["questions"];

		const result = await classify(
			model,
			{ state: { text: "x" }, questions },
			{ apiKey: "secret", fetch, maxRetries: 0 },
		);

		assert.equal(result.stopReason, "error");
		assert.deepEqual(Object.keys(result.answers), []);
	});

	it("sends one yes/no description when only one is given", async () => {
		const { fetch, requests } = capturingFetch(() =>
			Response.json({ answers: { done: { type: "noul", noul: 0.2, confidence: 0.8 } } }),
		);

		await classify(
			model,
			{
				state: { text: "x" },
				questions: { done: { type: "bool", instructions: "Damaged?", criteria: { true: "Broken", false: "" } } },
			},
			{ apiKey: "secret", fetch },
		);

		assert.deepEqual(requests[0]?.body.questions, {
			done: { type: "noul", instructions: "Damaged?", criteria: { true_description: "Broken" } },
		});
	});

	it("sends an option with a non-ASCII space inside it as a stand-in", async () => {
		const { fetch, requests } = capturingFetch(() =>
			Response.json({
				answers: {
					size: { type: "choice", choice: "o001", probabilities: { o000: 0.1, o001: 0.9 }, confidence: 0.9 },
				},
			}),
		);

		const result = await classify(
			model,
			{
				state: { text: "x" },
				questions: {
					size: { type: "choice", instructions: "Size", criteria: { small: "", "extra\u00a0large": "" } },
				},
			},
			{ apiKey: "secret", fetch },
		);

		assert.deepEqual(requests[0]?.body.questions, {
			size: { type: "choice", instructions: "Size", criteria: { o000: "small", o001: "extra\u00a0large" } },
		});
		const size = result.answers.size;
		assert.equal(size?.type === "choice" ? size.choice : undefined, "extra\u00a0large");
	});

	it("names the caller's questions and options in errors about stand-ins", async () => {
		const questions: ClassifierContext["questions"] = {
			"review.status": { type: "choice", instructions: "Status", criteria: { " pending": "", approved: "" } },
			"review.merged": { type: "bool", instructions: "Merged?", criteria: { true: "", false: "" } },
		};
		const choice = { type: "choice", choice: "o000", probabilities: { o000: 2, o001: 0 }, confidence: 1 };
		const invalid = capturingFetch(() =>
			Response.json({ answers: { q000: choice, q001: { type: "noul", noul: 0.5, confidence: 0.5 } } }),
		);
		const refused = capturingFetch(() =>
			Response.json({ error: { code: 400, message: "questions.q001 is too long" } }, { status: 400 }),
		);
		const state = { text: "x" };

		const outOfRange = await classify(model, { state, questions }, { apiKey: "secret", fetch: invalid.fetch });
		const rejected = await classify(model, { state, questions }, { apiKey: "secret", fetch: refused.fetch });

		assert.ok(outOfRange.errorMessage?.includes("review.status. pending"), outOfRange.errorMessage);
		assert.doesNotMatch(outOfRange.errorMessage ?? "", /q000|o000/u);
		assert.ok(rejected.errorMessage?.includes("questions.review.merged is too long"), rejected.errorMessage);
	});

	it("names a missing renamed question by the caller's ID", async () => {
		const { fetch } = capturingFetch(() => Response.json({ answers: {} }));

		const result = await classify(
			model,
			{
				state: { text: "x" },
				questions: {
					"review.merged": { type: "bool", instructions: "Merged?", criteria: { true: "", false: "" } },
				},
			},
			{ apiKey: "secret", fetch },
		);

		assert.equal(result.stopReason, "error");
		assert.ok(result.errorMessage?.includes("did not return an answer for review.merged"), result.errorMessage);
	});

	it("sends names Gemini accepts unchanged", async () => {
		const { fetch, requests } = capturingFetch(ok);

		await classify(model, context, { apiKey: "secret", fetch });

		assert.deepEqual(Object.keys(requests[0]?.body.questions as object), ["category", "satisfaction", "approved"]);
	});
});

import { describe, expect, it } from "bun:test";
import * as AIError from "@oh-my-pi/pi-ai/error";
import { getBundledModel } from "@oh-my-pi/pi-catalog/models";
import {
	inputBlocks,
	ledgerEntries,
	planTurn,
	replayPrompt,
	toolResultDelivery,
} from "@oh-my-pi/pi-ai/providers/antigravity-cli/reconcile";
import {
	NON_AUDIO_PLACEHOLDER,
	NON_VIDEO_PLACEHOLDER,
	sendsAudioInputOnWire,
	sendsVideoInputOnWire,
} from "@oh-my-pi/pi-ai/providers/vision-guard";
import type {
	AudioContent,
	ImageContent,
	Message,
	TextContent,
	UserMessage,
	VideoDataContent,
	VideoReferenceContent,
} from "@oh-my-pi/pi-ai/types";
import { assistantMessage, toolResultMessage } from "./helpers/uai2";

function user(content: string | (TextContent | ImageContent)[]): UserMessage {
	return { role: "user", content, timestamp: 0 };
}

/** A model agy serves without native audio or video (Claude, GPT-OSS). */
const NO_MEDIA = { audio: false, video: false };
/** agy's Gemini models: audio blocks and embedded video blobs reach the model. */
const AV = { audio: true, video: true };

function img(data: string): ImageContent {
	return { type: "image", data, mimeType: "image/png" };
}

/** A finished agy turn: read a file, then answer. */
function turn(): Message[] {
	return [
		user("check foo"),
		assistantMessage([{ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "foo" } }]),
		toolResultMessage("agy_1", "x".repeat(200)),
		assistantMessage([{ type: "text", text: "done" }], { stopReason: "stop" }),
	];
}

describe("antigravity-cli planTurn", () => {
	it("resumes the live conversation after omp prunes a tool result agy already received", () => {
		const messages = turn();
		const ledger = { entries: ledgerEntries(messages) };
		messages[2] = toolResultMessage("agy_1", "[Uneventful result elided]", { prunedAt: 1 });
		const next = user("commit and push the changes");

		expect(planTurn([...messages, next], ledger)).toEqual({ kind: "resume", toolResult: undefined, input: [next] });
	});

	it("reseeds when a tool result changes without being pruned or a pruned result belongs to another call", () => {
		const rewritten = turn();
		const ledger = { entries: ledgerEntries(rewritten) };
		rewritten[2] = toolResultMessage("agy_1", "different output");
		expect(planTurn([...rewritten, user("next")], ledger).kind).toBe("fresh");

		const foreign = turn();
		foreign[2] = toolResultMessage("agy_2", "[Uneventful result elided]", { prunedAt: 1 });
		expect(planTurn([...foreign, user("next")], ledger).kind).toBe("fresh");
	});

	it("resumes after shaking assistant text and thinking while clamping a user image", () => {
		const fence = "```ts\nconst oldSource = true;\n```";
		const answer = assistantMessage(
			[
				{ type: "thinking", thinking: "old reasoning" },
				{ type: "text", text: `Original answer\n${fence}\nKeep this` },
			],
			{ stopReason: "stop" },
		);
		const messages = [user([{ type: "text", text: `Analyze\n${fence}` }, img("A")]), answer];
		const ledger = { entries: ledgerEntries(messages) };
		const next = user("latest request");
		const reduced = user([
			{ type: "text", text: "Analyze\n[shaken ~10 tokens]" },
			{ type: "text", text: "[1 image omitted: provider image limit]" },
		]);
		const shaken = assistantMessage([{ type: "text", text: "Original answer\n[shaken ~10 tokens]\nKeep this" }]);
		expect(planTurn([reduced, shaken, next], ledger)).toEqual({
			kind: "resume",
			toolResult: undefined,
			input: [next],
		});
	});

	it("reseeds if a shake placeholder conceals an edit to non-eligible text", () => {
		const messages = [user("Please keep this instruction"), ...turn().slice(1)];
		const ledger = { entries: ledgerEntries(messages) };
		messages[0] = user("[shaken ~20 tokens]");
		expect(planTurn([...messages, user("next")], ledger).kind).toBe("fresh");
	});

	it("reseeds when dropping thinking also changes a tool call", () => {
		const call = { type: "toolCall" as const, id: "agy_1", name: "read", arguments: { path: "foo" } };
		const messages = [user("check foo"), assistantMessage([{ type: "thinking", thinking: "old" }, call])];
		const ledger = { entries: ledgerEntries(messages), pendingToolCallId: call.id };
		const result = toolResultMessage(call.id);
		const edited = assistantMessage([{ ...call, arguments: { path: "bar" } }]);
		expect(planTurn([messages[0], edited, result], ledger).kind).toBe("fresh");
	});

	it("resumes across multi-step, reminder-prefixed image-only, and stacked count+byte clamps", () => {
		const reminder = { type: "text" as const, text: "<system-reminder>Today: 2026-12-05</system-reminder>" };
		const messages: Message[] = [
			user([reminder, img("D")]),
			assistantMessage([{ type: "text", text: "ok0" }], { stopReason: "stop" }),
			user([{ type: "text", text: "compare" }, img("A"), img("B"), img("C")]),
			assistantMessage([{ type: "text", text: "ok" }], { stopReason: "stop" }),
		];
		const ledger1 = { entries: ledgerEntries(messages) };
		messages[0] = user([reminder, { type: "text", text: "[image omitted: provider image limit]" }]);
		messages[2] = user([
			{ type: "text", text: "compare" },
			img("C"),
			{ type: "text", text: "[1 image omitted: provider image limit]" },
			{ type: "text", text: "[1 image omitted: provider image limit]" },
		]);
		const next1 = user("step 1");
		expect(planTurn([...messages, next1], ledger1)).toEqual({
			kind: "resume",
			toolResult: undefined,
			input: [next1],
		});

		const ledger2 = { entries: ledgerEntries([...messages, next1]) };
		messages[2] = user([
			{ type: "text", text: "compare" },
			{ type: "text", text: "[3 images omitted: provider image limit]" },
		]);
		const next2 = user("step 2");
		expect(planTurn([...messages, next1, next2], ledger2)).toEqual({
			kind: "resume",
			toolResult: undefined,
			input: [next2],
		});
	});

	it.each<[string, (TextContent | ImageContent)[]]>([
		[
			"text changed",
			[
				{ type: "text", text: "edited" },
				img("A"),
				{ type: "text", text: "after" },
				{ type: "text", text: "[1 image omitted: provider image limit]" },
			],
		],
		[
			"image swapped",
			[
				{ type: "text", text: "before" },
				img("OTHER"),
				{ type: "text", text: "after" },
				{ type: "text", text: "[1 image omitted: provider image limit]" },
			],
		],
		[
			"image moved across text",
			[
				{ type: "text", text: "before" },
				img("B"),
				{ type: "text", text: "after" },
				{ type: "text", text: "[1 image omitted: provider image limit]" },
			],
		],
		["unlabelled drop", [{ type: "text", text: "before" }, img("A"), { type: "text", text: "after" }]],
	])("reseeds on %s", (_label, replacement) => {
		const messages: Message[] = [
			user([{ type: "text", text: "before" }, img("A"), { type: "text", text: "after" }, img("B")]),
			assistantMessage([{ type: "text", text: "ok" }], { stopReason: "stop" }),
		];
		const ledger = { entries: ledgerEntries(messages) };
		messages[0] = user(replacement);
		expect(planTurn([...messages, user("next")], ledger).kind).toBe("fresh");
	});
});

describe("antigravity-cli toolResultDelivery", () => {
	it("keeps small text inline over MCP and sends nothing ahead of it", () => {
		expect(toolResultDelivery(toolResultMessage("agy_1", "x".repeat(8 * 1024)), NO_MEDIA)).toEqual({
			mcp: { content: [{ type: "text", text: "x".repeat(8 * 1024) }], isError: false },
			prompt: [],
		});
	});

	it("moves text over agy's MCP inline limit, measured in UTF-8 bytes, into a tool_result prompt block", () => {
		// 3,000 CJK chars = 9,000 UTF-8 bytes: under the limit in UTF-16 units, over it in bytes.
		const text = "表".repeat(3000);
		const image = img("c21hbGw=");
		const delivery = toolResultDelivery(
			toolResultMessage("agy_1", "", { content: [{ type: "text", text }, image], isError: true }),
			NO_MEDIA,
		);

		expect(delivery.mcp).toEqual({
			content: [
				{
					type: "text",
					text: '[Full output delivered in the matching <tool_result id="agy_1" name="read" error="true"> prompt block]',
				},
			],
			isError: true,
		});
		expect(delivery.prompt).toEqual([
			{ type: "text", text: '<tool_result id="agy_1" name="read" error="true">' },
			{ type: "text", text },
			image,
			{ type: "text", text: "</tool_result>" },
		]);
	});

	it("keeps small text inline but moves images into the prompt block", () => {
		const image = img("c21hbGw=");
		const delivery = toolResultDelivery(
			toolResultMessage("agy_1", "", { content: [{ type: "text", text: "Read image" }, image] }),
			NO_MEDIA,
		);

		expect(delivery.mcp.content).toEqual([
			{ type: "text", text: "Read image" },
			{ type: "text", text: '[Images delivered in the matching <tool_result id="agy_1" name="read"> prompt block]' },
		]);
		expect(delivery.prompt.slice(1)).toEqual([image, { type: "text", text: "</tool_result>" }]);
	});
});

describe("antigravity-cli replayPrompt", () => {
	it("resumes the running turn when a mid-turn transcript ends in a tool result", () => {
		const blocks = replayPrompt(turn().slice(0, 3), NO_MEDIA);
		const last = blocks.at(-1);

		expect(blocks).toContainEqual({ type: "text", text: "check foo" });
		expect(blocks.at(-2)).toEqual({ type: "text", text: "</conversation-checkpoint>" });
		expect(last?.type === "text" && last.text).toContain("latest user request in the checkpoint");
	});

	it("sends trailing input after the checkpoint without a resume instruction", () => {
		const blocks = replayPrompt([...turn(), user("commit and push the changes")], NO_MEDIA);

		expect(blocks.at(-2)).toEqual({ type: "text", text: "</conversation-checkpoint>" });
		expect(blocks.at(-1)).toEqual({ type: "text", text: "commit and push the changes" });
	});

	it("classifies an oversized replay as a context overflow", async () => {
		const error = (() => {
			try {
				replayPrompt([user("x".repeat(150_001))], NO_MEDIA);
			} catch (error) {
				return error;
			}
			throw new Error("replayPrompt accepted a transcript above the replay limit");
		})();
		const finalized = await AIError.finalize(error, { api: "antigravity-acp", provider: "antigravity-cli" });

		expect(AIError.is(finalized.id, AIError.Flag.ContextOverflow)).toBe(true);
		expect(
			AIError.isContextOverflow({
				stopReason: finalized.stopReason,
				errorId: finalized.id,
				errorMessage: finalized.message,
			}),
		).toBe(true);
	});

	it("replays omission notices for historical user and tool-result audio/video attachments", () => {
		const audio: AudioContent = { type: "audio", data: "QVVESU8=", mimeType: "audio/mpeg" };
		const video: VideoDataContent = { type: "video_data", data: "VklERU8=", mimeType: "video/mp4" };
		const messages: Message[] = [
			{ role: "user", content: [{ type: "text", text: "watch" }, video], timestamp: 0 },
			assistantMessage([{ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "a.mp3" } }]),
			toolResultMessage("agy_1", "", { content: [{ type: "text", text: "ok" }, audio] }),
			assistantMessage([{ type: "text", text: "done" }], { stopReason: "stop" }),
		];
		const blocks = replayPrompt([...messages, user("next")], NO_MEDIA);
		expect(blocks).toContainEqual({ type: "text", text: NON_VIDEO_PLACEHOLDER });
		expect(blocks).toContainEqual({ type: "text", text: NON_AUDIO_PLACEHOLDER });
	});

	it("replays historical audio and video natively when the model takes them", () => {
		const audio: AudioContent = { type: "audio", data: "QVVESU8=", mimeType: "audio/mpeg" };
		const video: VideoDataContent = { type: "video_data", data: "VklERU8=", mimeType: "video/mp4" };
		const messages: Message[] = [
			{ role: "user", content: [{ type: "text", text: "watch" }, video], timestamp: 0 },
			assistantMessage([{ type: "toolCall", id: "agy_1", name: "read", arguments: { path: "a.mp3" } }]),
			toolResultMessage("agy_1", "", { content: [{ type: "text", text: "ok" }, audio] }),
			assistantMessage([{ type: "text", text: "done" }], { stopReason: "stop" }),
		];
		const blocks = replayPrompt([...messages, user("next")], AV);
		expect(blocks).toContainEqual({
			type: "resource",
			resource: { uri: "attachment:video.mp4", mimeType: "video/mp4", blob: "VklERU8=" },
		});
		expect(blocks).toContainEqual({ type: "audio", data: "QVVESU8=", mimeType: "audio/mpeg" });
		expect(blocks).not.toContainEqual({ type: "text", text: NON_AUDIO_PLACEHOLDER });
	});
});

describe("antigravity-cli native media", () => {
	it("delivers tool-result audio and video in the prompt block and names them media over MCP", () => {
		const audio: AudioContent = { type: "audio", data: "QVVESU8=", mimeType: "audio/flac" };
		const video: VideoDataContent = { type: "video_data", data: "VklERU8=", mimeType: "video/quicktime" };
		const delivery = toolResultDelivery(
			toolResultMessage("agy_1", "", { content: [{ type: "text", text: "Video clip" }, video, audio] }),
			AV,
		);

		expect(delivery.mcp.content).toEqual([
			{ type: "text", text: "Video clip" },
			{ type: "text", text: '[Media delivered in the matching <tool_result id="agy_1" name="read"> prompt block]' },
		]);
		expect(delivery.prompt.slice(1, -1)).toEqual([
			{ type: "resource", resource: { uri: "attachment:video.mov", mimeType: "video/quicktime", blob: "VklERU8=" } },
			{ type: "audio", data: "QVVESU8=", mimeType: "audio/flac" },
		]);
	});

	it("keeps previews and placeholders for media without bytes or a model that cannot take it", () => {
		const preview = img("cHJldmlldw==");
		const uploaded: VideoDataContent = {
			type: "video_data",
			data: "",
			mimeType: "video/mp4",
			preview,
			providerFile: { provider: "google", uri: "https://files/abc" },
		};
		const reference: VideoReferenceContent = {
			type: "video",
			videoId: "v1",
			sourcePath: "/tmp/v.mp4",
			mimeType: "video/mp4",
		};
		const audio: AudioContent = { type: "audio", data: "QVVESU8=", mimeType: "audio/mpeg" };
		const message: UserMessage = { role: "user", content: [uploaded, reference, audio], timestamp: 0 };

		expect(inputBlocks(message, AV)).toEqual([
			preview,
			{ type: "text", text: NON_VIDEO_PLACEHOLDER },
			{ type: "audio", data: "QVVESU8=", mimeType: "audio/mpeg" },
		]);
		expect(inputBlocks(message, { audio: false, video: true }).at(-1)).toEqual({
			type: "text",
			text: NON_AUDIO_PLACEHOLDER,
		});
	});

	it("sends audio and video only for agy's Gemini models", () => {
		const gemini = getBundledModel("antigravity-cli", "gemini-4-neon");
		const claude = getBundledModel("antigravity-cli", "claude-opus-5-5");
		expect([sendsAudioInputOnWire(gemini), sendsVideoInputOnWire(gemini)]).toEqual([true, true]);
		expect([sendsAudioInputOnWire(claude), sendsVideoInputOnWire(claude)]).toEqual([false, false]);
	});
});

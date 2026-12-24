// OpenCode's system-prompt hook. The experiment sets exactly one study prompt.
// The HTTP client, its authentication and its provenance remain OpenCode's own.
export const studySystem = async () => ({
  "experimental.chat.system.transform": async (_input, output) => {
    if (!process.env.AAMAS_STUDY_SYSTEM) throw new Error("Missing research prompt");
    output.system.splice(0, output.system.length, process.env.AAMAS_STUDY_SYSTEM);
  },
});

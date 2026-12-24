# What brainµ-mcp is for

Neuroscientists and AI developers use agents to work with BrainToken and neural tokens for data processing, representation learning and neuroscience research.

## Four questions that guide development

1. **How can researchers turn recordings into representations for learning and discovery?** Preserve ordered codebook IDs for language models and expose continuous features at the encoder, quantizer and decoder. Keep time, space, trials and paired observations traceable. A researcher can screen for links to stimuli, behavior or other modalities across datasets, then test a finding on independent recordings.
2. **How can researchers reuse data that someone has already tokenized?** Let them inspect BrainRosetta archives, find relevant observations and retrieve what is available without repeating inference. State which assets a given operation needs. Preserve the original splits, recording identity and units.
3. **Can researchers perform familiar neuroscience analyses with these data?** Recover signals in physical units when possible and carry their clocks, geometry and masks into existing analysis software. Use the same analysis on matched original observations as an independent reference. Report the scientific contrast and its uncertainty.
4. **What information does a tokenizer retain for a particular task?** Let researchers choose the question and the external method. Keep evaluation software independent. Return aligned arrays that researchers can reuse with their chosen method.

## Decide where a change belongs

Start with the research decision and the smallest operation that would help. Follow one observation from its source through selection, alignment, combination, readout and export. Identify where the researcher loses information or has to repeat work.

- Put reusable operations in code when their inputs, outputs and failure conditions can be specified and independently checked. Prioritize mistakes that could silently change a conclusion. A calculation being deterministic is only one consideration.
- Expose an operation through MCP when an agent needs to perform it directly. Extend an existing operation if it has the same inputs and purpose. A new default tool should serve a distinct decision across studies. Keep specialized workflows opt-in when they prescribe a particular model, analysis or figure.
- Use the skill to explain how to choose operations, interpret returned fields and verify assumptions. Keep the only source in `skills/brainmu-neural-analysis/SKILL.md`. Client installations are copies. Required data checks belong in code.
- Leave hypotheses, study-specific pairing, calibration, controls, statistical methods and interpretation to researchers and their agents. When several studies require the same operation, reassess it against these criteria. Preserve a direct handoff to independent code.

## Preserve scientific meaning

Keep observation IDs, clocks, units, spatial support, masks, encoding context and source splits traceable. Report actual inclusion, exclusions and the data used for fitting. Honor a supplied split or explain why it cannot be used. Keep preprocessing learned from held-out observations out of the training process.

Expose saved BrainToken stages and normalization statistics separately. Treat IDs as categories within a codebook. Distinguish the full source of a statistic from the interval selected for a question. Compare individual and joint representations on identical observations and splits. Make weighting and missing-data handling explicit.

## Verify and maintain

- Test against source data, independent numerical calculations or published reference implementations. Include a failure case where a plausible input would change the result. Check the installed distribution as well as the checkout.
- After development, refresh the local editable installation and client skill copies. Reload the local MCP connection and check the running server version against the distribution. Use a fresh stdio process to test the installed code.
- For research workflow changes, start fresh agents without development history. Give the same research question to an MCP-only agent and to one with MCP, the skill and code execution. Record actual tool calls, external code, exclusions, failures and what each environment accomplished. Evaluate scientific claims separately from task completion.
- Keep general tests and reusable public examples in the repository. Keep study reports, data, credentials, machine paths and local orchestration outside tracked content. Isolate runs, retain the evidence needed to review results and remove disposable artifacts. Maintain English source and documentation and the Chinese user guide.

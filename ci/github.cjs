// Copyright (c) 2026, Lu Lu
const fs = require('node:fs');
const crypto = require('node:crypto');
const standardChecks = {
  // Preserve the existing required context configured in branch protection.
  gate: 'DeepEP / A5 HT',
  groups: [
    ['DeepEP / NPU / Environment and Package', /^(environment|package)$/],
    ['DeepEP / Mesh PCIe / Dispatch', /^dispatch$/],
    ['DeepEP / Mesh PCIe / Combine', /^combine$/],
    ['DeepEP / MegaMoE', /^megamoe$/],
  ],
};
const autoChecks = {
  gate: 'DeepEP / Auto HT',
  groups: [
    ['DeepEP / Auto / Environment and Package', /^(environment|package)$/],
    ['DeepEP / Auto / Dispatch', /^dispatch-/],
    ['DeepEP / Auto / Combine', /^combine-/],
  ],
};

function checksFor(mode) {
  return mode === 'auto' ? autoChecks : standardChecks;
}

function contextsFor(mode) {
  const { gate, groups } = checksFor(mode);
  return [gate, ...groups.map(([name]) => name)];
}

function request(env) {
  if (!/^[1-9][0-9]*$/.test(env.CI_PR || '') || !Number.isSafeInteger(Number(env.CI_PR))) {
    throw new Error('Invalid PR number');
  }
  if (!['quick', 'full', 'auto'].includes(env.CI_MODE)) throw new Error('Invalid CI mode');
  return { pull_number: Number(env.CI_PR), mode: env.CI_MODE };
}

function expectedStages(world, mode) {
  if (![2, 4, 8].includes(world)) throw new Error('Expected EP2, EP4 or EP8');
  const setup = ['environment', 'package'];
  if (mode === 'auto') {
    return [...setup, ...['server', ...(world === 8 ? ['rank'] : [])].flatMap(dedup => [
      `dispatch-${dedup}`, `combine-${dedup}-bf16`, `combine-${dedup}-fp8`, `combine-${dedup}-no-weights`,
    ])];
  }
  return [...setup, 'dispatch', 'combine', 'megamoe'];
}

function validateProgress(report, env) {
  const expected = {
    schema: 1, head_sha: env.CI_HEAD_SHA, base_sha: env.CI_BASE_SHA,
    trusted_sha: env.CI_TRUSTED_SHA, run_id: env.GITHUB_RUN_ID,
    run_attempt: env.GITHUB_RUN_ATTEMPT, mode: env.CI_MODE, pr: env.CI_PR,
  };
  for (const [key, value] of Object.entries(expected)) {
    if (report[key] !== value) throw new Error(`Report identity mismatch: ${key}`);
  }
  if (!['success', 'failure'].includes(report.status)) throw new Error('Invalid NPU report result');
  const stages = expectedStages(report.world, report.mode);
  if (!Array.isArray(report.stages) || report.stages.length > stages.length ||
      report.stages.some((s, i) => s?.name !== stages[i] ||
        (s.status !== 'success' && !(s.status === 'failure' && report.status === 'failure' &&
          ((i >= 2 && report.mode !== 'auto') || i === report.stages.length - 1))))) {
    throw new Error('Invalid or out-of-order NPU stages');
  }
}

function validateReport(report, env) {
  validateProgress(report, env);
  if (report.status !== 'success') throw new Error('NPU execution did not succeed');
  if (!/^[a-f0-9]{64}$/.test(report.wheel_sha256 || '') ||
      !/^[a-f0-9]{64}$/.test(report.source_sha256 || '')) throw new Error('Missing artifact identity');
  if (report.stages.length !== expectedStages(report.world, report.mode).length) {
    throw new Error('Required NPU stages are missing');
  }
}

function readReport(filename) {
  const stat = fs.lstatSync(filename);
  if (!stat.isFile() || stat.size > 1024 * 1024) throw new Error('Invalid report file type or size');
  return JSON.parse(fs.readFileSync(filename, 'utf8'));
}

function validateRanks(root, report, check) {
  const auto = report.mode === 'auto';
  const directory = `${root}/${auto ? 'auto' : 'mesh-pcie'}/${check}`;
  const reports = fs.readdirSync(directory).filter(name => /^rank-.*\.json$/.test(name));
  if (reports.length !== report.world) throw new Error(`Wrong rank report count for ${check}`);
  const tokens = report.mode === 'full' ? 257 : 32;
  for (let rank = 0; rank < report.world; rank++) {
    const data = readReport(`${directory}/rank-${rank}.json`);
    if (data.rank !== rank || data.world_size !== report.world || data.passed !== true ||
        !Number.isInteger(data.checks) || data.checks < 1 || data.source_sha256 !== report.source_sha256 ||
        data.tokens !== tokens) {
      throw new Error(`Invalid rank evidence for ${check}, rank ${rank}`);
    }
    if (auto) {
      if (check.startsWith('combine-') && (data.dispatch_checked !== true || data.notify_checked !== true)) {
        throw new Error(`Auto Combine did not verify Dispatch and Notify, rank ${rank}`);
      }
    } else if (data.checks !== 4 || data.check !== check || data.machine_type !== 'mesh_pcie' || data.transport !== 'mte') {
      throw new Error(`Invalid rank evidence for ${check}, rank ${rank}`);
    }
  }
}

function validateMegaMoE(root, report) {
  const directory = `${root}/megamoe`;
  for (let rank = 0; rank < report.world; rank++) {
    const rankPath = `${directory}/rank_${rank}`;
    const manifest = readReport(`${rankPath}/manifest.json`);
    const model = manifest.config?.model;
    if (manifest.rank !== rank || manifest.ep_size !== report.world || manifest.mode !== 'accuracy' ||
        manifest.input !== 'bf16' || manifest.routing !== 'balanced' || manifest.api !== 'fp8_fp4_mega_moe' ||
        manifest.device_communication !== 'shmem_mte' || manifest.build?.source_sha256 !== report.source_sha256 ||
        manifest.build?.megamoe?.enabled !== true || model?.hidden !== 1024 || model.intermediate_hidden !== 256 ||
        model.num_experts !== 8 || model.num_topk !== 2 || model.num_shared_experts !== 0) {
      throw new Error(`Invalid MegaMoE manifest for rank ${rank}`);
    }
    const accuracy = readReport(`${rankPath}/bs_32/accuracy.json`);
    if (!Array.isArray(accuracy) || accuracy.length !== report.world ||
        accuracy.some((item, index) => item?.rank !== index || item.passed !== true ||
          item.total_tokens !== 32 || item.checked_token_count !== 32 ||
          item.counts_equal !== true || item.cumulative_counts_equal !== true)) {
      throw new Error(`Invalid MegaMoE accuracy evidence for rank ${rank}`);
    }
  }
}

async function validateArtifacts(root, report) {
  const directory = `${root}/package/dist`;
  const wheels = fs.readdirSync(directory).filter(name => name.endsWith('.whl'));
  if (wheels.length !== 1) throw new Error('Expected exactly one wheel artifact');
  const hash = crypto.createHash('sha256');
  for await (const chunk of fs.createReadStream(`${directory}/${wheels[0]}`)) hash.update(chunk);
  if (hash.digest('hex') !== report.wheel_sha256) throw new Error('Archived wheel checksum mismatch');
  const validation = readReport(`${root}/package/validation.json`);
  if (validation.wheel_sha256 !== report.wheel_sha256 ||
      validation.build_info?.source_sha256 !== report.source_sha256 || validation.runtime_ranks !== 0 ||
      validation.build_info?.megamoe?.enabled !== (report.mode !== 'auto')) {
    throw new Error('Package validation identity mismatch');
  }
}

async function markPending({ github, context }) {
  const pr = context.payload.pull_request;
  const { data } = await github.rest.repos.getCombinedStatusForRef({
    ...context.repo, ref: pr.head.sha, per_page: 100,
  });
  const initialized = new Set(data.statuses.map(status => status.context));
  for (const name of contextsFor('quick').filter(name => !initialized.has(name))) {
    await github.rest.repos.createCommitStatus({
      ...context.repo, sha: pr.head.sha, context: name, state: 'pending', target_url: pr.html_url,
      description: 'Awaiting a collaborator to run /run-npu-ci quick or full',
    });
  }
}

function runUrl(context) {
  return `${context.serverUrl}/${context.repo.owner}/${context.repo.repo}/actions/runs/${context.runId}`;
}

async function requireTriggerAccess(github, repo, username, minimumPermission) {
  if (!username) throw new Error('The NPU run must identify its requester');
  const { data } = await github.rest.repos.getCollaboratorPermissionLevel({ ...repo, username });
  // GitHub reports Maintain as write in the base permission field.
  if (data.permission !== 'admin' && data.permission !== minimumPermission) {
    throw new Error(`Repository ${minimumPermission} access is required`);
  }
}

async function getReadyPullRequest(github, repo, pull_number, defaultBranch) {
  const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number });
  if (pr.state !== 'open' || pr.draft || !pr.head.repo || pr.base.ref !== defaultBranch) {
    throw new Error('Expected an open, ready PR targeting the default branch');
  }
  return pr;
}

async function dispatchFromComment({ github, context }) {
  const match = context.payload.comment.body.trim().match(/^\/run-npu-ci(?:\s+(quick|full|auto))?$/);
  if (!match) return;

  const { actor, issue, repo } = context;
  await requireTriggerAccess(github, repo, actor, 'write');
  const { data } = await github.rest.repos.get(repo);
  await getReadyPullRequest(github, repo, issue.number, data.default_branch);
  await github.rest.actions.createWorkflowDispatch({
    ...repo, workflow_id: 'npu-ci.yml', ref: data.default_branch,
    inputs: { pr_number: String(issue.number), ci_mode: match[1] || 'quick', requested_by: actor },
  });
}

async function prepare({ github, context, core, env }) {
  const { pull_number, mode } = request(env);
  const actor = env.CI_TRIGGERING_ACTOR || context.actor;
  const dispatchedByBot = actor === 'github-actions[bot]';
  const username = dispatchedByBot ? env.CI_REQUESTED_BY : actor;
  await requireTriggerAccess(github, context.repo, username, dispatchedByBot ? 'write' : 'admin');
  const { data: repo } = await github.rest.repos.get(context.repo);
  if (context.ref !== `refs/heads/${repo.default_branch}`) throw new Error('Run the default branch CI definition');
  const pr = await getReadyPullRequest(github, context.repo, pull_number, repo.default_branch);
  const { data: branch } = await github.rest.repos.getBranch({ ...context.repo, branch: pr.base.ref });
  for (const sha of [pr.head.sha, branch.commit.sha]) {
    if (!/^[a-f0-9]{40}$/.test(sha)) throw new Error('Invalid source revision');
  }
  if (branch.commit.sha !== env.CI_TRUSTED_SHA) {
    throw new Error('Default branch changed before validation; start a new run');
  }
  for (const name of contextsFor(mode)) {
    await github.rest.repos.createCommitStatus({
      ...context.repo, sha: pr.head.sha, context: name, state: 'pending',
      description: mode === 'auto' ? 'Auto HT build and correctness checks queued' : 'Single-host NPU checks queued',
      target_url: runUrl(context),
    });
  }
  core.setOutput('head_sha', pr.head.sha);
  core.setOutput('head_repo', pr.head.repo.full_name);
  core.setOutput('base_sha', branch.commit.sha);
  core.setOutput('base_ref', pr.base.ref);
}

async function prepareDaily({ github, context, env }) {
  if (!['quick', 'full'].includes(env.CI_MODE)) throw new Error('DeepEP Nightly CI supports only quick and full');
  const actor = env.CI_TRIGGERING_ACTOR || context.actor;
  await requireTriggerAccess(github, context.repo, actor, 'write');
  const { data: repo } = await github.rest.repos.get(context.repo);
  if (context.ref !== `refs/heads/${repo.default_branch}`) throw new Error('Run DeepEP Nightly CI on the default branch');
  if (!/^[0-9a-f]{40}$/.test(context.sha) || context.sha !== env.CI_TRUSTED_SHA) {
    throw new Error('Default branch source must match the workflow revision');
  }
}

function stageResults(mode, report, verified, invalid) {
  const stages = report ? expectedStages(report.world, report.mode) : [];
  const completed = new Map(report?.stages.map(stage => [stage.name, stage.status]));
  return checksFor(mode).groups.map(([name, pattern]) => {
    const required = stages.filter(stage => pattern.test(stage));
    const failed = required.find(stage => completed.get(stage) === 'failure' || invalid.has(stage));
    const count = required.filter(stage => verified.has(stage)).length;
    const success = required.length > 0 && count === required.length;
    let description = 'No verified NPU result';
    if (success) description = `${count}/${required.length} stages passed`;
    else if (failed) description = invalid.get(failed) || `Failed at ${failed}`;
    else if (report) description = `${count}/${required.length} stages verified`;
    return { context: name, state: success ? 'success' : 'failure', description: description.slice(0, 140) };
  });
}

async function summarizeRun({ core, env, title, checkRequest, checkRevision }) {
  let state = 'failure';
  let description;
  let report;
  const verified = new Set();
  const invalid = new Map();
  try {
    const prNumber = checkRequest?.();
    if (env.CI_DOWNLOAD_RESULT !== 'success') throw new Error('NPU artifact download did not succeed');
    const directory = `${env.GITHUB_WORKSPACE}/reports`;
    const candidate = readReport(`${directory}/result.json`);
    validateProgress(candidate, env);
    report = candidate;
    if (checkRevision) await checkRevision(prNumber);
    const completed = new Map(report.stages.map(stage => [stage.name, stage.status]));
    if (completed.get('environment') === 'success') verified.add('environment');
    if (completed.get('package') === 'success') {
      await validateArtifacts(directory, report);
      verified.add('package');
      for (const check of expectedStages(report.world, report.mode).slice(2)) {
        if (completed.get(check) !== 'success') continue;
        try {
          if (check === 'megamoe') validateMegaMoE(directory, report);
          else validateRanks(directory, report, check);
          verified.add(check);
        } catch (error) {
          invalid.set(check, error.message);
        }
      }
    }
    if (invalid.size) throw new Error([...invalid.values()].join('; '));
    if (env.CI_A5_RESULT !== 'success') {
      const failed = report.stages.filter(stage => stage.status === 'failure').map(stage => stage.name);
      if (failed.length) throw new Error(`NPU failed at ${failed.join(', ')}`);
      if (report.device_selection_failed === true && verified.has('package') && report.world === 2 &&
          report.mode !== 'auto') {
        throw new Error('NPU selection failed: need two OK or WARNING devices in one CPU locality');
      }
      throw new Error('NPU job did not succeed');
    }
    validateReport(report, env);
    state = 'success';
    description = report.mode === 'auto'
      ? `Auto HT EP${report.world}: package, dispatch and combine passed`
      : `Mesh PCIe EP${report.world} ${env.CI_MODE}: package, dispatch, combine and MegaMoE passed`;
  } catch (error) {
    description = error.message;
    core.setFailed(description);
  }
  const stages = stageResults(env.CI_MODE, report, verified, invalid);
  await core.summary.addHeading(title).addRaw(`${state}: ${description}`, true).addTable([
    ['Check', 'Result', 'Details'],
    ...stages.map(result => [result.context, result.state, result.description]),
  ]).write();
  return { state, description, stages };
}

async function finalize({ github, context, core, env }) {
  const { state, description, stages } = await summarizeRun({
    core, env, title: 'DeepEP single-host NPU CI',
    checkRequest: () => request(env).pull_number,
    checkRevision: async pull_number => {
      const { data: pr } = await github.rest.pulls.get({ ...context.repo, pull_number });
      if (pr.state !== 'open' || pr.draft || pr.head.sha !== env.CI_HEAD_SHA || pr.base.ref !== env.CI_BASE_REF) {
        throw new Error('PR changed during CI; run again after updating the PR');
      }
      const { data: base } = await github.rest.repos.getBranch({ ...context.repo, branch: env.CI_BASE_REF });
      if (base.commit.sha !== env.CI_BASE_SHA) throw new Error('Base changed during CI; update the PR and run again');
    },
  });
  const { gate } = checksFor(env.CI_MODE);
  // Publish the aggregate after all diagnostics are recorded.
  for (const status of [...stages, { context: gate, state, description: description.slice(0, 140) }]) {
    await github.rest.repos.createCommitStatus({
      ...context.repo, sha: env.CI_HEAD_SHA, ...status, target_url: runUrl(context),
    });
  }
}

async function finalizeDaily({ core, env }) {
  await summarizeRun({ core, env, title: 'DeepEP Nightly CI' });
}

module.exports = {
  markPending, dispatchFromComment, prepare, finalize, prepareDaily, finalizeDaily,
  request, validateReport, validateArtifacts, expectedStages,
};

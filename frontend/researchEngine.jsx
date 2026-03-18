import { startTransition, useEffect, useMemo, useState } from 'react';

const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000';
const RUN_OPTIONS = [
	{ value: 'all', label: 'Run all 6 agents' },
	{ value: 'literature', label: 'Literature agent' },
	{ value: 'drug_discovery', label: 'Drug discovery agent' },
	{ value: 'clinical_trials', label: 'Clinical trials agent' },
	{ value: 'genomics', label: 'Genomics agent' },
	{ value: 'diagnostics', label: 'Diagnostics agent' },
	{ value: 'research_synthesis', label: 'Research synthesis agent' },
];
const STARTER_PROMPTS = [
	'Metformin type 2 diabetes cardiovascular outcomes',
	'Breast cancer immunotherapy biomarkers',
	'TP53 variants and targeted therapy resistance',
	'Aspirin adverse events elderly population',
];

function formatSize(bytes) {
	if (!bytes && bytes !== 0) {
		return 'Unknown size';
	}
	if (bytes < 1024) {
		return `${bytes} B`;
	}
	if (bytes < 1024 * 1024) {
		return `${(bytes / 1024).toFixed(1)} KB`;
	}
	return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function buildAbsoluteUrl(path) {
	if (!path) {
		return '#';
	}
	if (path.startsWith('http://') || path.startsWith('https://')) {
		return path;
	}
	return `${API_BASE}${path}`;
}

function summarizeAgentResult(agentResult) {
	if (!agentResult || agentResult.error) {
		return agentResult?.error ?? 'Run did not complete.';
	}

	const skillResults = agentResult.skill_results ?? {};
	const statuses = Object.values(skillResults)
		.map((result) => result?.status)
		.filter(Boolean);
	const okCount = statuses.filter((status) => status === 'ok').length;

	return `${okCount}/${statuses.length || 0} skills completed in ${agentResult.elapsed_seconds ?? '?'}s`;
}

export default function ResearchEngineApp() {
	const [query, setQuery] = useState(STARTER_PROMPTS[0]);
	const [runMode, setRunMode] = useState('all');
	const [extraJson, setExtraJson] = useState('{\n  "max_results": 5\n}');
	const [health, setHealth] = useState(null);
	const [agents, setAgents] = useState({});
	const [reports, setReports] = useState([]);
	const [result, setResult] = useState(null);
	const [loading, setLoading] = useState(true);
	const [running, setRunning] = useState(false);
	const [error, setError] = useState('');

	const healthSummary = useMemo(() => {
		if (!health) {
			return { totalSkills: '--', sourcesUp: '--', agentCount: '--' };
		}

		const sourcesUp = Object.values(health.data_sources ?? {}).filter(Boolean).length;
		return {
			totalSkills: health.total_skills ?? 0,
			sourcesUp,
			agentCount: Object.keys(health.agents ?? {}).length,
		};
	}, [health]);

	async function loadDashboard() {
		setLoading(true);
		setError('');
		try {
			const [healthResponse, agentsResponse, reportsResponse] = await Promise.all([
				fetch(`${API_BASE}/health`),
				fetch(`${API_BASE}/agents`),
				fetch(`${API_BASE}/reports-index`),
			]);

			if (!healthResponse.ok || !agentsResponse.ok || !reportsResponse.ok) {
				throw new Error('Backend responded with an error while loading dashboard data.');
			}

			const [healthData, agentsData, reportsData] = await Promise.all([
				healthResponse.json(),
				agentsResponse.json(),
				reportsResponse.json(),
			]);

			startTransition(() => {
				setHealth(healthData);
				setAgents(agentsData);
				setReports(reportsData.files ?? []);
			});
		} catch (loadError) {
			setError(loadError.message || 'Could not reach the backend API.');
		} finally {
			setLoading(false);
		}
	}

	useEffect(() => {
		loadDashboard();
	}, []);

	async function handleRunResearch(event) {
		event.preventDefault();
		setRunning(true);
		setError('');

		let parsedKwargs = {};
		if (extraJson.trim()) {
			try {
				parsedKwargs = JSON.parse(extraJson);
			} catch {
				setRunning(false);
				setError('Advanced options must be valid JSON.');
				return;
			}
		}

		try {
			const endpoint = runMode === 'all' ? `${API_BASE}/research` : `${API_BASE}/agent`;
			const payload = runMode === 'all'
				? { query, kwargs: parsedKwargs }
				: { agent_name: runMode, query, kwargs: parsedKwargs };

			const response = await fetch(endpoint, {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(payload),
			});

			const responseData = await response.json();
			if (!response.ok) {
				throw new Error(responseData.detail || responseData.error || 'Run failed.');
			}

			startTransition(() => {
				setResult(responseData);
			});

			await loadDashboard();
		} catch (runError) {
			setError(runError.message || 'Research run failed.');
		} finally {
			setRunning(false);
		}
	}

	const renderedAgentResults = useMemo(() => {
		if (!result) {
			return [];
		}
		if (result.results) {
			return Object.entries(result.results);
		}
		if (result.agent) {
			return [[result.agent.replace('Agent', '').toLowerCase(), result]];
		}
		return [];
	}, [result]);

	return (
		<div className="app-shell">
			<section className="hero">
				<div className="hero-grid">
					<div>
						<div className="eyebrow">Clinical Intelligence Workbench</div>
						<h1>Medical research orchestration for evidence-heavy decisions.</h1>
						<p>
							Run all six agents or target a specialist workflow, inspect live system health,
							and access generated reports directly from one control surface.
						</p>

						<div className="hero-metrics">
							<div className="metric-card">
								<div className="metric-label">Agents Online</div>
								<div className="metric-value">{healthSummary.agentCount}</div>
							</div>
							<div className="metric-card">
								<div className="metric-label">Skills Available</div>
								<div className="metric-value">{healthSummary.totalSkills}</div>
							</div>
							<div className="metric-card">
								<div className="metric-label">Sources Reachable</div>
								<div className="metric-value">{healthSummary.sourcesUp}</div>
							</div>
						</div>
					</div>

					<div className="hero-side">
						<div className="status-panel">
							<div className="status-header">
								<strong>System readiness</strong>
								<span className={`status-pill ${health?.status ?? 'degraded'}`}>
									{health?.status ?? 'loading'}
								</span>
							</div>

							<div className="status-grid">
								<div className="status-item">
									Ollama
									<strong>{health?.ollama_available ? 'Available' : 'Offline'}</strong>
								</div>
								<div className="status-item">
									Memory entries
									<strong>{health?.memory_entries ?? 0}</strong>
								</div>
							</div>
						</div>

						<div className="status-panel">
							<div className="status-header">
								<strong>Report storage</strong>
								<span className="chip healthy">Workspace reports/</span>
							</div>
							<p className="section-copy">
								Reports are now served from the workspace-level folder and exposed through the API.
							</p>
						</div>
					</div>
				</div>
			</section>

			<div className="content-grid">
				<div className="panel">
					<div className="section-header">
						<div>
							<h2 className="section-title">Launch Research Run</h2>
							<p className="section-copy">
								Send one query through the full engine or a single specialist agent. Advanced options are passed directly to the backend.
							</p>
						</div>
						<button className="ghost-button" type="button" onClick={loadDashboard} disabled={loading || running}>
							Refresh panel
						</button>
					</div>

					<form onSubmit={handleRunResearch}>
						<div className="controls-grid">
							<div className="field-stack">
								<div className="field">
									<label htmlFor="query">Research query</label>
									<textarea
										id="query"
										value={query}
										onChange={(event) => setQuery(event.target.value)}
										placeholder="Enter a clinical, translational, or drug research question"
									/>
								</div>

								<div className="helper-row">
									{STARTER_PROMPTS.map((prompt) => (
										<button
											key={prompt}
											className="ghost-button"
											type="button"
											onClick={() => setQuery(prompt)}
										>
											{prompt}
										</button>
									))}
								</div>
							</div>

							<div className="field-stack">
								<div className="field">
									<label htmlFor="runMode">Execution mode</label>
									<select id="runMode" value={runMode} onChange={(event) => setRunMode(event.target.value)}>
										{RUN_OPTIONS.map((option) => (
											<option key={option.value} value={option.value}>{option.label}</option>
										))}
									</select>
								</div>

								<div className="field">
									<label htmlFor="extraJson">Advanced options JSON</label>
									<textarea
										id="extraJson"
										value={extraJson}
										onChange={(event) => setExtraJson(event.target.value)}
										placeholder={'{\n  "max_results": 5\n}'}
									/>
								</div>
							</div>
						</div>

						<div className="actions">
							<button className="primary-button" type="submit" disabled={running || loading}>
								{running ? 'Running research...' : 'Run research'}
							</button>
							<button
								className="secondary-button"
								type="button"
								disabled={running}
								onClick={() => {
									setQuery('');
									setExtraJson('{\n  "max_results": 5\n}');
									setResult(null);
									setError('');
								}}
							>
								Reset session
							</button>
						</div>

						{error ? <div className="error-banner">{error}</div> : null}

						<div className="footer-note">
							Frontend target: <strong>localhost:3000</strong>. Backend target: <strong>{API_BASE}</strong>.
						</div>
					</form>
				</div>

				<div className="side-stack">
					<section className="agent-panel">
						<div className="section-header">
							<div>
								<h2 className="section-title">Agent Map</h2>
								<p className="section-copy">Live backend metadata loaded from /agents.</p>
							</div>
						</div>

						{loading ? (
							<div className="empty-state">Loading agent metadata...</div>
						) : (
							<div className="agent-grid">
								{Object.entries(agents).map(([name, agent]) => (
									<article key={name} className="agent-card">
										<h3>{name.replaceAll('_', ' ')}</h3>
										<p>{agent.description}</p>
										<div className="skill-badges">
											{(agent.skills ?? []).map((skill) => (
												<span key={skill} className="badge">{skill}</span>
											))}
										</div>
									</article>
								))}
							</div>
						)}
					</section>

					<section className="report-panel">
						<div className="section-header">
							<div>
								<h2 className="section-title">Saved Reports</h2>
								<p className="section-copy">Latest outputs from the backend and test runs.</p>
							</div>
						</div>

						{reports.length === 0 ? (
							<div className="empty-state">No reports indexed yet.</div>
						) : (
							<div className="report-list">
								{reports.map((report) => (
									<article className="report-item" key={report.name}>
										<h3>{report.name}</h3>
										<p>{formatSize(report.size_bytes)}</p>
										<div className="report-meta">
											<a className="report-link" href={buildAbsoluteUrl(report.url)} target="_blank" rel="noreferrer">
												Open report
											</a>
										</div>
									</article>
								))}
							</div>
						)}
					</section>
				</div>
			</div>

			<section className="result-panel" style={{ marginTop: 24 }}>
				<div className="section-header">
					<div>
						<h2 className="section-title">Run Output</h2>
						<p className="section-copy">Agent execution summaries and raw payload for debugging or audit use.</p>
					</div>
				</div>

				{!result ? (
					<div className="empty-state">Run a query to populate this panel.</div>
				) : (
					<>
						<div className="result-toolbar">
							{result.report_files?.json ? (
								<a className="report-link" href={result.report_files.json} target="_blank" rel="noreferrer">JSON report</a>
							) : null}
							{result.report_files?.markdown ? (
								<a className="report-link" href={result.report_files.markdown} target="_blank" rel="noreferrer">Markdown report</a>
							) : null}
							<span className={`chip ${result.errors && Object.keys(result.errors).length ? 'error' : 'healthy'}`}>
								{result.success === false ? 'partial failure' : 'result ready'}
							</span>
						</div>

						{renderedAgentResults.length > 0 ? (
							<div className="result-grid">
								{renderedAgentResults.map(([agentName, agentResult]) => (
									<article className="result-card" key={agentName}>
										<div className="section-header">
											<h3>{agentName.replaceAll('_', ' ')}</h3>
											<span className={`chip ${agentResult?.success === false ? 'error' : 'healthy'}`}>
												{agentResult?.success === false ? 'attention' : 'ok'}
											</span>
										</div>
										<p className="result-summary">{summarizeAgentResult(agentResult)}</p>
										<div className="inline-list">
											{(agentResult?.skills_run ?? []).map((skill) => (
												<span key={skill} className="badge">{skill}</span>
											))}
										</div>
									</article>
								))}
							</div>
						) : null}

						<pre className="json-block">{JSON.stringify(result, null, 2)}</pre>
					</>
				)}
			</section>
		</div>
	);
}

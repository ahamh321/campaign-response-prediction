import { useEffect, useState, type FormEvent } from 'react'
import {
  Activity, ArrowUpRight, BarChart3, CheckCircle2, ChevronRight, CircleAlert,
  Clock3, Database, Download, FileUp, Gauge, LayoutDashboard, Menu, RefreshCw,
  ShieldCheck, Sparkles, Target, Users, X
} from 'lucide-react'
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip, BarChart, Bar, XAxis, YAxis, CartesianGrid } from 'recharts'
import { errorMessage, getMetrics, getReadiness, predict, predictBatch } from './api'
import type { Client, Metrics, Prediction } from './types'

const initial: Client = {
  age: 35, job: 'management', marital: 'married', education: 'tertiary',
  default: 'no', housing: 'yes', loan: 'no', contact: 'cellular',
  month: 'may', day: 15, campaign: 1, pdays: -1, previous: 0, poutcome: 'unknown'
}
const options: Record<string, string[]> = {
  job: ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired', 'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown'],
  marital: ['divorced', 'married', 'single', 'unknown'], education: ['primary', 'secondary', 'tertiary', 'unknown'],
  default: ['no', 'yes', 'unknown'], housing: ['no', 'yes', 'unknown'], loan: ['no', 'yes', 'unknown'],
  contact: ['cellular', 'telephone', 'unknown'], month: ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'],
  poutcome: ['failure', 'other', 'success', 'unknown']
}
const fieldLabels: Record<keyof Client, string> = {
  age: 'Age', job: 'Occupation', marital: 'Marital status', education: 'Education',
  default: 'Credit in default', housing: 'Housing loan', loan: 'Personal loan',
  contact: 'Contact channel', month: 'Campaign month', day: 'Day of month',
  campaign: 'Contacts in campaign', pdays: 'Days since previous contact',
  previous: 'Previous contacts', poutcome: 'Previous campaign outcome'
}
const pct = (n: number) => `${(n * 100).toFixed(1)}%`

function App() {
  const [page, setPage] = useState<'overview'|'predict'|'batch'|'model'>('overview')
  const [form, setForm] = useState<Client>(initial)
  const [result, setResult] = useState<Prediction | null>(null)
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [ready, setReady] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [batchRows, setBatchRows] = useState<Client[]>([])
  const [batchResults, setBatchResults] = useState<Prediction[]>([])
  const [mobileNav, setMobileNav] = useState(false)

  async function refresh() {
    try {
      const [m] = await Promise.all([getMetrics(), getReadiness()])
      setMetrics(m); setReady(true); setError('')
    } catch (e) { setReady(false); setError(errorMessage(e)) }
  }
  useEffect(() => { void refresh() }, [])

  const update = (key: keyof Client, value: string) => setForm(old => ({
    ...old, [key]: ['age','day','campaign','pdays','previous'].includes(key) ? Number(value) : value
  }))
  async function submitPrediction(e: FormEvent) {
    e.preventDefault(); setLoading(true); setError(''); setResult(null)
    try { setResult(await predict(form)) } catch (e) { setError(errorMessage(e)) } finally { setLoading(false) }
  }
  async function submitBatch() {
    setLoading(true); setError(''); setBatchResults([])
    try { const response = await predictBatch(batchRows); setBatchResults(response.predictions) }
    catch (e) { setError(errorMessage(e)) } finally { setLoading(false) }
  }
  function parseCsv(text: string) {
    const lines = text.trim().split(/\r?\n/)
    if (lines.length < 2) throw new Error('CSV must contain a header and at least one client row.')
    const headers = lines[0].split(',').map(x => x.trim())
    const required = Object.keys(initial)
    const missing = required.filter(x => !headers.includes(x))
    if (missing.length) throw new Error(`Missing CSV columns: ${missing.join(', ')}`)
    if (lines.length - 1 > 500) throw new Error('Upload up to 500 clients at a time.')
    const rows = lines.slice(1).filter(Boolean).map((line, index) => {
      const cells = line.split(',')
      const raw: Record<string,string> = {}
      headers.forEach((h,i) => raw[h] = (cells[i] || '').trim())
      const nums = ['age','day','campaign','pdays','previous']
      const client = Object.fromEntries(required.map(k => [k, nums.includes(k) ? Number(raw[k]) : raw[k]])) as Client
      if (Object.values(client).some(v => v === '' || (typeof v === 'number' && !Number.isFinite(v))))
        throw new Error(`Invalid or missing value on CSV row ${index + 2}.`)
      return client
    })
    setBatchRows(rows); setBatchResults([]); setError('')
  }
  function downloadResults() {
    const rows = batchRows.map((r,i) => ({...r, prediction: batchResults[i]?.prediction, probability_yes: batchResults[i]?.probabilities.yes}))
    const keys = Object.keys(rows[0] || {})
    const csv = [keys.join(','), ...rows.map(r => keys.map(k => String((r as Record<string,unknown>)[k] ?? '')).join(','))].join('\n')
    const url = URL.createObjectURL(new Blob([csv], {type:'text/csv'}))
    const a = document.createElement('a'); a.href = url; a.download = 'campaign-predictions.csv'; a.click(); URL.revokeObjectURL(url)
  }

  const nav = [
    {id:'overview' as const, label:'Overview', icon:LayoutDashboard},
    {id:'predict' as const, label:'Single prediction', icon:Target},
    {id:'batch' as const, label:'Batch prediction', icon:Users},
    {id:'model' as const, label:'Model insights', icon:BarChart3},
  ]
  const yesRate = metrics?.target_distribution ? metrics.target_distribution.yes / (metrics.target_distribution.yes + metrics.target_distribution.no) : 0
  const chartData = metrics ? [{name:'No', value:metrics.target_distribution.no},{name:'Yes',value:metrics.target_distribution.yes}] : []
  const confusionData = metrics?.confusion_matrix ? [
    {label:'Actual no', predictedNo:metrics.confusion_matrix[0][0], predictedYes:metrics.confusion_matrix[0][1]},
    {label:'Actual yes', predictedNo:metrics.confusion_matrix[1][0], predictedYes:metrics.confusion_matrix[1][1]}
  ] : []

  return <div className="app-shell">
    <aside className={`sidebar ${mobileNav?'sidebar-open':''}`}>
      <div className="brand"><div className="brand-mark"><Sparkles size={20}/></div><div><b>CampaignIQ</b><span>RESPONSE INTELLIGENCE</span></div><button className="mobile-close" onClick={()=>setMobileNav(false)}><X size={18}/></button></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav>{nav.map(item => <button key={item.id} className={`nav-item ${page===item.id?'active':''}`} onClick={()=>{setPage(item.id);setMobileNav(false)}}><item.icon size={18}/><span>{item.label}</span>{page===item.id&&<ChevronRight size={16} className="nav-chevron"/>}</button>)}</nav>
      <div className="sidebar-bottom">
        <div className="sidebar-card"><div className="side-card-icon"><ShieldCheck size={17}/></div><b>Pre-contact safe</b><p>Duration is excluded to prevent data leakage.</p></div>
        <div className="profile"><div className="avatar">CI</div><div><b>Campaign workspace</b><span>Prediction environment</span></div></div>
      </div>
    </aside>
    {mobileNav&&<div className="scrim" onClick={()=>setMobileNav(false)}/>}
    <main className="main">
      <header className="topbar"><button className="menu-button" onClick={()=>setMobileNav(true)}><Menu/></button><div className="breadcrumbs">Workspace <ChevronRight size={14}/> <b>{nav.find(n=>n.id===page)?.label}</b></div><div className="top-actions"><span className={`status ${ready?'online':'offline'}`}><i/>{ready?'Model operational':'Model unavailable'}</span><button className="icon-button" title="Refresh status" onClick={()=>void refresh()}><RefreshCw size={17}/></button></div></header>
      <div className="content">
        {error&&<div className="alert"><CircleAlert size={18}/><span>{error}</span><button onClick={()=>setError('')}><X size={16}/></button></div>}
        {page==='overview'&&<><div className="page-heading"><div><div className="eyebrow">CAMPAIGN ANALYTICS <span>•</span> MODEL WORKSPACE</div><h1>Good decisions start<br className="mobile-break"/> with better predictions.</h1><p>Understand campaign response propensity and identify clients most likely to subscribe.</p></div><button className="primary-button" onClick={()=>setPage('predict')}><Target size={17}/> Make a prediction <ArrowUpRight size={16}/></button></div>
          <div className="hero-panel"><div className="hero-copy"><div className="hero-kicker"><span className="pulse-dot"/> PREDICTIVE MODEL <span className="hero-version">v1.0.0</span></div><h2>Turn customer data<br/>into campaign clarity.</h2><p>Estimate term-deposit subscription likelihood before the first contact — using a leakage-aware machine learning pipeline.</p><button className="hero-link" onClick={()=>setPage('model')}>Explore model insights <ArrowUpRight size={16}/></button></div><div className="hero-graphic"><div className="orb orb-one"/><div className="orb orb-two"/><div className="graphic-card"><div className="graphic-top"><span>SUBSCRIPTION PROPENSITY</span><Activity size={16}/></div><div className="graphic-score">78<span>%</span></div><div className="graphic-line"><i/></div><div className="graphic-foot"><span>Illustrative visualization</span><span className="trend">↗ Positive signal</span></div></div><div className="graphic-ring"><div className="ring-inner"><Target size={27}/></div></div></div></div>
          <div className="section-title"><div><h2>Model at a glance</h2><p>Evaluation metrics from the held-out test set</p></div><span className="muted-label">STRATIFIED 80 / 20 SPLIT</span></div>
          <div className="metric-grid">{[
            {label:'Precision',value:metrics?pct(metrics.precision):'—',sub:'Positive predictions correct',icon:Target,tone:'violet'},
            {label:'Recall',value:metrics?pct(metrics.recall):'—',sub:'Actual subscribers found',icon:Activity,tone:'blue'},
            {label:'F1 score',value:metrics?pct(metrics.f1):'—',sub:'Precision and recall balance',icon:Gauge,tone:'green'},
            {label:'ROC AUC',value:metrics?pct(metrics.roc_auc):'—',sub:'Ranking discrimination',icon:BarChart3,tone:'amber'}
          ].map(m=><div className="metric-card" key={m.label}><div className={`metric-icon ${m.tone}`}><m.icon size={18}/></div><span className="metric-label">{m.label}</span><strong>{m.value}</strong><small>{m.sub}</small></div>)}</div>
          <div className="overview-grid"><div className="panel"><div className="panel-heading"><div><h3>Dataset composition</h3><p>Target distribution in source data</p></div><Database size={18}/></div><div className="donut-wrap">{metrics?<><ResponsiveContainer width="55%" height={180}><PieChart><Pie data={chartData} dataKey="value" nameKey="name" innerRadius={55} outerRadius={78} paddingAngle={4}><Cell fill="#4f46e5"/><Cell fill="#18a889"/></Pie><Tooltip/></PieChart></ResponsiveContainer><div className="donut-legend"><b>{metrics.rows.toLocaleString()}</b><span>Total records</span><div><i className="legend-dot indigo"/>No <strong>{metrics.target_distribution.no.toLocaleString()}</strong></div><div><i className="legend-dot teal"/>Yes <strong>{metrics.target_distribution.yes.toLocaleString()}</strong></div></div></>:<div className="empty-state">Train the model to load dataset insights.</div>}</div></div>
            <div className="panel"><div className="panel-heading"><div><h3>Model readiness</h3><p>Service and artifact status</p></div><Activity size={18}/></div><div className="readiness-row"><span className={`readiness-icon ${ready?'good':'bad'}`}>{ready?<CheckCircle2/>:<CircleAlert/>}</span><div><b>{ready?'Model loaded successfully':'Model not ready'}</b><span>{ready?'Prediction endpoints are available':'Run the training script to create the model artifact.'}</span></div></div><div className="readiness-details"><div><span>API service</span><b>{ready?'Connected':'Unavailable'}</b></div><div><span>Pipeline artifact</span><b>{ready?'Loaded':'Missing'}</b></div><div><span>Model version</span><b>1.0.0</b></div></div><button className="text-button" onClick={()=>void refresh()}>Check connection <ArrowUpRight size={15}/></button></div></div>
          <div className="note-banner"><ShieldCheck size={20}/><div><b>Designed for pre-contact decisions</b><span>Call duration is intentionally excluded because it is only known after the call. The model uses information available before outreach.</span></div></div>
        </>}
        {page==='predict'&&<><div className="page-heading compact"><div><div className="eyebrow">PREDICTION STUDIO</div><h1>Single client prediction</h1><p>Enter client and campaign attributes to estimate subscription propensity.</p></div></div><div className="prediction-layout"><form className="panel form-panel" onSubmit={submitPrediction}><div className="panel-heading"><div><h3>Client profile</h3><p>All fields are required for a valid prediction.</p></div><span className="required-tag">14 FEATURES</span></div><div className="form-grid">{(Object.keys(initial) as (keyof Client)[]).map(key=><label className="field" key={key}><span>{fieldLabels[key]}</span>{options[key]?<select value={String(form[key])} onChange={e=>update(key,e.target.value)}>{options[key].map(v=><option key={v} value={v}>{v}</option>)}</select>:<input type="number" required value={form[key]} min={key==='age'?18:key==='day'?1:key==='pdays'?-1:key==='campaign'?1:0} max={key==='age'?120:key==='day'?31:undefined} onChange={e=>update(key,e.target.value)}/>}</label>)}</div><div className="form-foot"><span><ShieldCheck size={15}/> Duration is not collected or used.</span><button className="primary-button" disabled={loading||!ready}>{loading?'Predicting…':'Generate prediction'} <ArrowUpRight size={16}/></button></div></form><div className="result-column"><div className="panel result-panel"><div className="panel-heading"><div><h3>Prediction result</h3><p>Client subscription likelihood</p></div><Sparkles size={18}/></div>{result?<><div className={`result-status ${result.subscribed?'positive':'negative'}`}><span>{result.subscribed?'Likely to subscribe':'Unlikely to subscribe'}</span><b>{result.prediction.toUpperCase()}</b></div><div className="probability-title">CLASS PROBABILITIES</div><div className="prob-row"><div><span>Yes · Subscribe</span><b>{pct(result.probabilities.yes)}</b></div><div className="progress"><i style={{width:pct(result.probabilities.yes)}}/></div></div><div className="prob-row"><div><span>No · Not subscribe</span><b>{pct(result.probabilities.no)}</b></div><div className="progress gray"><i style={{width:pct(result.probabilities.no)}}/></div></div><div className="result-disclaimer">Model probabilities are estimates, not guarantees. Use them as decision support alongside campaign context.</div></>:<div className="result-placeholder"><div className="placeholder-icon"><Target size={25}/></div><b>Your prediction will appear here</b><span>Complete the client profile and generate a prediction to see the result.</span></div>}</div><div className="mini-info"><Clock3 size={17}/><span><b>Pre-contact model</b> — every input is designed to be available before outreach.</span></div></div></div></>}
        {page==='batch'&&<><div className="page-heading compact"><div><div className="eyebrow">BULK PREDICTION</div><h1>Batch prediction</h1><p>Score multiple clients in one request and export the results.</p></div></div><div className="panel batch-panel"><div className="upload-zone"><FileUp size={27}/><h3>Upload a client CSV</h3><p>CSV must include all 14 feature columns. Maximum 500 clients.</p><label className="secondary-button">Choose CSV file<input type="file" accept=".csv,text/csv" hidden onChange={async e=>{const file=e.target.files?.[0];if(file)try{parseCsv(await file.text())}catch(err){setError(err instanceof Error?err.message:'Could not parse CSV')}}}/></label><span className="upload-hint">Comma-separated · UTF-8 · no duration column</span></div>{batchRows.length>0&&<div className="batch-summary"><div><b>{batchRows.length} clients ready</b><span>File parsed. Ready to send to the prediction API.</span></div><button className="primary-button" onClick={()=>void submitBatch()} disabled={loading||!ready}>{loading?'Scoring…':'Run batch prediction'} <ArrowUpRight size={16}/></button></div>}{batchResults.length>0&&<><div className="batch-summary"><div><b>Prediction complete</b><span>{batchResults.filter(r=>r.subscribed).length} likely subscribers out of {batchResults.length} clients.</span></div><button className="secondary-button" onClick={downloadResults}><Download size={16}/> Export CSV</button></div><div className="table-wrap"><table><thead><tr><th>Client</th><th>Prediction</th><th>Yes probability</th></tr></thead><tbody>{batchResults.map((r,i)=><tr key={i}><td>Client {i+1}</td><td><span className={`pill ${r.subscribed?'pill-yes':'pill-no'}`}>{r.prediction}</span></td><td>{pct(r.probabilities.yes)}</td></tr>)}</tbody></table></div></>}</div><div className="note-banner"><FileUp size={19}/><div><b>CSV format</b><span>Required headers: age, job, marital, education, default, housing, loan, contact, month, day, campaign, pdays, previous, poutcome.</span></div></div></>}
        {page==='model'&&<><div className="page-heading compact"><div><div className="eyebrow">MODEL PERFORMANCE</div><h1>Model insights</h1><p>Transparent evaluation on a stratified holdout test set.</p></div></div>{metrics?<><div className="metric-grid">{[{label:'Precision',value:pct(metrics.precision)},{label:'Recall',value:pct(metrics.recall)},{label:'F1 score',value:pct(metrics.f1)},{label:'ROC AUC',value:pct(metrics.roc_auc)}].map(m=><div className="metric-card" key={m.label}><span className="metric-label">{m.label}</span><strong>{m.value}</strong><small>Holdout test set</small></div>)}</div><div className="overview-grid"><div className="panel"><div className="panel-heading"><div><h3>Confusion matrix</h3><p>Actual vs predicted class counts</p></div></div><div className="matrix"><div/><b>Predicted no</b><b>Predicted yes</b><b>Actual no</b><strong>{metrics.confusion_matrix[0][0]}</strong><strong>{metrics.confusion_matrix[0][1]}</strong><b>Actual yes</b><strong>{metrics.confusion_matrix[1][0]}</strong><strong>{metrics.confusion_matrix[1][1]}</strong></div><div className="matrix-caption">Rows are actual labels; columns are predicted labels. Class order: no, yes.</div></div><div className="panel"><div className="panel-heading"><div><h3>Training snapshot</h3><p>Dataset and split information</p></div></div><div className="readiness-details"><div><span>Dataset</span><b>UCI Bank Marketing</b></div><div><span>Total rows</span><b>{metrics.rows.toLocaleString()}</b></div><div><span>Training rows</span><b>{metrics.train_rows.toLocaleString()}</b></div><div><span>Test rows</span><b>{metrics.test_rows.toLocaleString()}</b></div><div><span>Split</span><b>80 / 20 stratified</b></div><div><span>Feature count</span><b>14</b></div></div></div></div><div className="panel chart-panel"><div className="panel-heading"><div><h3>Confusion matrix distribution</h3><p>Correct and incorrect class predictions</p></div></div><div style={{width:'100%',height:230}}><ResponsiveContainer><BarChart data={confusionData}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="label"/><YAxis/><Tooltip/><Bar dataKey="predictedNo" name="Predicted no" fill="#6475db" radius={[5,5,0,0]}/><Bar dataKey="predictedYes" name="Predicted yes" fill="#19a889" radius={[5,5,0,0]}/></BarChart></ResponsiveContainer></div></div><div className="note-banner"><ShieldCheck size={20}/><div><b>Leakage control</b><span>The duration feature is excluded because it is only known after the call. All preprocessing is fitted within the training pipeline and reused unchanged during inference.</span></div></div></>:<div className="panel empty-state">Model metrics are not available. Train the model and restart the API.</div>}</>}
        <footer>CampaignIQ <span>•</span> Campaign response intelligence <span className="footer-right">Educational decision-support tool</span></footer>
      </div>
    </main>
  </div>
}
export default App

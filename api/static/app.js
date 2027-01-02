/* Ksae Tone Web Studio — Bilingual KH/EN Chord Player, Diagrams, Bar Grid, Verified Library & Admin/Mod Console */

const NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const NOTE_INDEX = Object.fromEntries(NOTES.map((n, i) => [n, i]));
const STRUCT_QUALITIES = [
  "maj", "min", "7", "maj7", "min7", "sus2", "sus4", "dim", "dim7", "hdim7", "aug", "6", "min6",
];
const QUALITY_SUFFIX = {
  maj: "", min: "m", "7": "7", maj7: "maj7", min7: "m7", sus2: "sus2", sus4: "sus4",
  dim: "dim", dim7: "dim7", hdim7: "m7b5", aug: "aug", "6": "6", min6: "m6",
};

const I18N = {
  en: {
    brand_sub: "AI Chord Studio",
    nav_analyze: "Analyze",
    nav_library: "Verified Songs",
    nav_wishes: "Song Requests",
    nav_admin: "Admin / Mod",
    hero_title: "Detect Basic & Rich Chords for Any Song or MV",
    hero_sub: "Upload an MP3, WAV, or Khmer MV video. Switch Basic & Rich chords, view guitar & piano shapes, apply Capo, and loop bars.",
    quota_today: "Daily limit",
    upload_prompt: "Drop an MP3, WAV, or MV (.mp4) here",
    upload_hint: "Chords stay synced with MV intros and talking scenes (N = No Chord).",
    btn_choose: "Choose Audio / MV",
    btn_analyze: "Analyze Chords",
    btn_demo: "Try Demo Song",
    current_chord: "Current Chord",
    next_chord: "Next",
    sheet_only_note: "Verified chord sheet loaded (no audio attached). Upload your own MP3/MV to play along, or click any chord below to inspect diagrams.",
    diagrams_title: "Guitar & Piano Diagram",
    inst_both: "Both",
    inst_guitar: "Guitar",
    inst_piano: "Piano",
    legend_bass: "Bass note",
    legend_tone: "Chord tones",
    chord_mode: "Chord Mode",
    mode_basic: "Basic (Maj/Min)",
    mode_rich: "Rich (7th / Slash)",
    capo_transpose: "Capo / Transpose",
    reset: "Reset",
    playback_speed: "Speed",
    practice_loop: "Practice Loop (A–B)",
    set_a: "Set A",
    set_b: "Set B",
    clear_loop: "Clear",
    metronome_click: "Beat Metronome Click",
    skip_intro: "Skip MV Intro",
    download_json: "Download JSON",
    unique_chords_title: "Chords in This Song (Click to view diagram)",
    timeline_title: "Chord Timeline (Click any chord to jump)",
    view_bars: "Bar Grid",
    view_segments: "Segments",
    library_title: "Moderator-Verified Song Library",
    library_sub: "Browse Khmer & international chord sheets reviewed by Ksae Tone moderators. Open any song for Capo and guitar/piano diagrams.",
    btn_search: "Search",
    open_sheet: "Open Chord Sheet",
    library_empty: "No verified songs published yet. Moderators can verify analyzed songs in Admin / Mod.",
    wish_title: "Request a Khmer or International Song",
    wish_sub: "Submit a song wish for our moderators to review, verify chords, and publish.",
    wish_quota_label: "Daily wishes left",
    wish_form_title: "New Song Request",
    field_song_title: "Song Title *",
    field_artist: "Artist",
    field_link: "MV / Audio Link (optional)",
    field_requester: "Your Name (optional)",
    field_notes: "Notes (optional)",
    btn_submit_wish: "Submit Request",
    wish_queue_title: "Community Request Queue",
    btn_refresh: "Refresh",
    setup_title: "Create First Admin Account",
    setup_sub: "No staff accounts exist yet. Create the initial Admin to manage limits, models, and moderators.",
    login_title: "Admin & Moderator Sign In",
    login_sub: "Moderators review song requests & chords. Admins also manage limits, engines, and staff.",
    field_username: "Username",
    field_password: "Password (min 6 chars)",
    btn_create_admin: "Create Admin",
    btn_sign_in: "Sign In",
    console_title: "Management Console",
    btn_logout: "Sign Out",
    tab_mod_wishes: "Moderate Requests",
    tab_mod_analyses: "Review Chords & .lab",
    tab_overview: "Overview & Android OTA",
    tab_settings: "Limits & Engine",
    tab_models: "Models",
    tab_staff: "Moderators & Staff",
    filter_all: "All Statuses",
    status_pending: "Pending",
    status_approved: "Approved",
    status_completed: "Completed",
    status_rejected: "Rejected",
    analyzed_songs: "Analyzed Songs",
    editor_title: "Structured Chord Reviewer & .lab Exporter",
    btn_add_row: "+ Add Row",
    editor_pick: "Select an analyzed song on the left to fix Root / Quality / Bass chords and export valid Harte .lab files for Kaggle training.",
    btn_save_verified: "Save & Mark Verified",
    btn_export_lab: "Download .lab",
    ota_title: "Android OTA Manifest (/latest.json)",
    ota_desc: "Your Android app checks this URL to switch models or toggle API vs. On-Device mode without a Play Store update.",
    settings_title: "User Request Limits & Engine Controls",
    set_analyze_limit: "Daily Analyze Limit / User",
    set_wish_limit: "Daily Song Requests / User",
    set_default_engine: "Default Android Engine",
    set_max_upload: "Max Upload Size (MB)",
    set_smooth: "Smooth Frames",
    set_min_dur: "Min Chord Duration (s)",
    set_bass_thresh: "Slash Bass Threshold",
    set_hmm_penalty: "HMM Stability Penalty",
    set_beat_sync: "Beat-Synced Decoding (snap chords to beats)",
    set_maintenance: "Maintenance Mode (pause guest uploads)",
    btn_save_settings: "Save Settings",
    register_model: "Register Model Version",
    field_version: "Version Tag *",
    field_model_name: "Display Name",
    field_model_dir: "Server Folder Path (for API)",
    field_model_url: "ONNX Download URL (for Android OTA)",
    field_config_url: "config.json URL (for Android OTA)",
    field_sha256: "SHA-256 Checksum",
    field_activate_now: "Activate immediately",
    btn_register_model: "Save Model Version",
    registered_models: "Registered Models",
    add_staff: "Add Moderator or Admin",
    field_role: "Role",
    btn_add_staff: "Create Account",
    staff_accounts: "Staff Accounts",
    unlimited: "Unlimited (Staff)",
    model_ready: "Active model loaded",
    model_missing: "No ONNX model loaded on server yet — use 'Try Demo Song' or activate a model in Admin.",
    analyzing: "Analyzing audio...",
    wish_submitted: "Song request submitted!",
    saved: "Saved!",
    empty_list: "Nothing here yet.",
    stat_today: "Analyses Today",
    stat_total: "Saved Songs",
    stat_verified: "Verified Chords",
    stat_pending: "Pending Wishes",
    stat_latency: "Avg Latency",
    stat_staff: "Active Staff",
  },
  km: {
    brand_sub: "ស្ទូឌីយោស្វែងរកអាគ័រ AI",
    nav_analyze: "ស្វែងរកអាគ័រ",
    nav_library: "បទបានពិនិត្យ",
    nav_wishes: "សំណើបទចម្រៀង",
    nav_admin: "គ្រប់គ្រង",
    hero_title: "ស្វែងរកអាគ័រសាមញ្ញ និងលម្អិត សម្រាប់បទចម្រៀង ឬ MV",
    hero_sub: "បញ្ចូល MP3, WAV ឬវីដេអូ MV ខ្មែរ។ មើលរូបអាគ័រហ្គីតា និងព្យាណូ ប្តូរ Capo និងលេងឡើងវិញតាមបារ។",
    quota_today: "កូតាប្រចាំថ្ងៃ",
    upload_prompt: "ទម្លាក់ឯកសារ MP3, WAV ឬ MV (.mp4) នៅទីនេះ",
    upload_hint: "អាគ័ររត់តាមវីដេអូ MV ដោយស្វ័យប្រវត្តិ (N = គ្មានអាគ័រ ពេលសន្ទនា ឬស្ងាត់)។",
    btn_choose: "ជ្រើសរើសបទ / MV",
    btn_analyze: "វិភាគអាគ័រ",
    btn_demo: "សាកល្បងបទគំរូ",
    current_chord: "អាគ័របច្ចុប្បន្ន",
    next_chord: "បន្ទាប់",
    sheet_only_note: "បានផ្ទុកតារាងអាគ័រដែលបានពិនិត្យរួច (គ្មានសំឡេងភ្ជាប់)។ ចុចលើអាគ័រណាមួយដើម្បីមើលរូបហ្គីតា និងព្យាណូ។",
    diagrams_title: "រូបអាគ័រហ្គីតា និងព្យាណូ",
    inst_both: "ទាំងពីរ",
    inst_guitar: "ហ្គីតា",
    inst_piano: "ព្យាណូ",
    legend_bass: "សំឡេង Bass",
    legend_tone: "ណោតអាគ័រ",
    chord_mode: "ទម្រង់អាគ័រ",
    mode_basic: "សាមញ្ញ (Basic)",
    mode_rich: "លម្អិត (7th / Slash)",
    capo_transpose: "Capo / ប្តូរកុង",
    reset: "ដើមវិញ",
    playback_speed: "ល្បឿន",
    practice_loop: "ហាត់លេងឡើងវិញ (A–B)",
    set_a: "កំណត់ A",
    set_b: "កំណត់ B",
    clear_loop: "លុប",
    metronome_click: "សំឡេងចង្វាក់ Metronome",
    skip_intro: "រំលង Intro MV",
    download_json: "ទាញយក JSON",
    unique_chords_title: "អាគ័រទាំងអស់ក្នុងបទនេះ (ចុចដើម្បីមើលរូប)",
    timeline_title: "តារាងអាគ័រតាមពេលវេលា (ចុចដើម្បីលោតទៅ)",
    view_bars: "តារាងបារ",
    view_segments: "តាមវិនាទី",
    library_title: "បណ្ណាល័យបទចម្រៀងដែលបានពិនិត្យរួច",
    library_sub: "ស្វែងរកតារាងអាគ័របទខ្មែរ និងអន្តរជាតិ ដែលបានពិនិត្យដោយ Moderator។ បើកមើល Capo និងរូបអាគ័រភ្លាមៗ។",
    btn_search: "ស្វែងរក",
    open_sheet: "បើកមើលអាគ័រ",
    library_empty: "មិនទាន់មានបទបានពិនិត្យទេ។ Moderator អាចបញ្ជាក់បទនៅក្នុងផ្ទាំង គ្រប់គ្រង។",
    wish_title: "ស្នើសុំបទចម្រៀងខ្មែរ ឬបរទេស",
    wish_sub: "ផ្ញើឈ្មោះបទចម្រៀង ដើម្បីឱ្យអ្នកត្រួតពិនិត្យ (Moderator) ពិនិត្យ និងកែសម្រួលអាគ័រ។",
    wish_quota_label: "សំណើនៅសល់ថ្ងៃនេះ",
    wish_form_title: "បង្កើតសំណើបទថ្មី",
    field_song_title: "ចំណងជើងបទចម្រៀង *",
    field_artist: "អ្នកចម្រៀង",
    field_link: "តំណ MV ឬសំឡេង (មិនបាច់ក៏បាន)",
    field_requester: "ឈ្មោះរបស់អ្នក (មិនបាច់ក៏បាន)",
    field_notes: "កំណត់សម្គាល់",
    btn_submit_wish: "ផ្ញើសំណើ",
    wish_queue_title: "បញ្ជីសំណើបទចម្រៀង",
    btn_refresh: "ផ្ទុកឡើងវិញ",
    setup_title: "បង្កើតគណនី Admin ដំបូង",
    setup_sub: "មិនទាន់មានគណនីគ្រប់គ្រងទេ។ បង្កើត Admin ដំបូងដើម្បីគ្រប់គ្រងកូតា ម៉ូដែល និង Moderator។",
    login_title: "ចូលប្រើប្រាស់ Admin & Moderator",
    login_sub: "Moderator ពិនិត្យសំណើ និងកែអាគ័រ។ Admin គ្រប់គ្រងកូតា ម៉ូដែល និងសមាជិក។",
    field_username: "ឈ្មោះគណនី",
    field_password: "ពាក្យសម្ងាត់ (យ៉ាងតិច ៦ តួ)",
    btn_create_admin: "បង្កើត Admin",
    btn_sign_in: "ចូលគណនី",
    console_title: "ផ្ទាំងគ្រប់គ្រង Ksae Tone",
    btn_logout: "ចាកចេញ",
    tab_mod_wishes: "ពិនិត្យសំណើបទ",
    tab_mod_analyses: "កែអាគ័រ & ទាញ .lab",
    tab_overview: "សង្ខេប & Android OTA",
    tab_settings: "កូតា & ម៉ាស៊ីន",
    tab_models: "ម៉ូដែល AI",
    tab_staff: "Moderator & ក្រុមការងារ",
    filter_all: "គ្រប់ស្ថានភាព",
    status_pending: "រង់ចាំ",
    status_approved: "អនុម័ត",
    status_completed: "រួចរាល់",
    status_rejected: "បដិសេធ",
    analyzed_songs: "បទដែលបានវិភាគ",
    editor_title: "កែសម្រួលអាគ័រ (Root / Quality / Bass) & ទាញ .lab",
    btn_add_row: "+ បន្ថែមជួរ",
    editor_pick: "ជ្រើសរើសបទនៅខាងឆ្វេង ដើម្បីកែ Root / Quality / Bass និងទាញឯកសារ .lab សម្រាប់ហ្វឹកហាត់ Kaggle។",
    btn_save_verified: "រក្សាទុក & បញ្ជាក់ត្រឹមត្រូវ",
    btn_export_lab: "ទាញយក .lab",
    ota_title: "ឯកសារ Android OTA (/latest.json)",
    ota_desc: "កម្មវិធី Android ពិនិត្យតំណនេះ ដើម្បីប្តូរម៉ូដែល ឬម៉ាស៊ីន ដោយមិនបាច់អាប់ដេតលើ Play Store។",
    settings_title: "កំណត់កូតាអ្នកប្រើប្រាស់ និងម៉ាស៊ីន AI",
    set_analyze_limit: "កូតាវិភាគបទ / ថ្ងៃ / អ្នកប្រើ",
    set_wish_limit: "កូតាស្នើបទ / ថ្ងៃ / អ្នកប្រើ",
    set_default_engine: "ម៉ាស៊ីនលំនាំដើមលើ Android",
    set_max_upload: "ទំហំឯកសារអតិបរមា (MB)",
    set_smooth: "កម្រិតរលូន (Smooth Frames)",
    set_min_dur: "រយៈពេលអាគ័រខ្លីបំផុត (វិនាទី)",
    set_bass_thresh: "កម្រិតជឿជាក់ Slash Bass",
    set_hmm_penalty: "កម្រិតស្ថេរភាពអាគ័រ (HMM)",
    set_beat_sync: "ផ្គូផ្គងអាគ័រតាមចង្វាក់ (Beat-Sync)",
    set_maintenance: "បើក Maintenance Mode (ផ្អាកអ្នកប្រើទូទៅ)",
    btn_save_settings: "រក្សាទុកការកំណត់",
    register_model: "ចុះឈ្មោះកំណែម៉ូដែលថ្មី",
    field_version: "លេខកំណែ (ឧ. v0.2.0) *",
    field_model_name: "ឈ្មោះបង្ហាញ",
    field_model_dir: "ទីតាំងម៉ូដែលលើ Server",
    field_model_url: "តំណទាញយក model.onnx (Android OTA)",
    field_config_url: "តំណទាញយក config.json (Android OTA)",
    field_sha256: "SHA-256 Checksum",
    field_activate_now: "ដាក់ឱ្យប្រើភ្លាមៗ",
    btn_register_model: "រក្សាទុកម៉ូដែល",
    registered_models: "បញ្ជីម៉ូដែលទាំងអស់",
    add_staff: "បន្ថែម Moderator ឬ Admin",
    field_role: "តួនាទី",
    btn_add_staff: "បង្កើតគណនី",
    staff_accounts: "គណនីក្រុមការងារ",
    unlimited: "គ្មានដែនកំណត់ (Staff)",
    model_ready: "ម៉ូដែល AI រួចរាល់",
    model_missing: "មិនទាន់មាន model.onnx លើ Server ទេ — អាចសាកល្បង 'បទគំរូ' ឬដាក់ម៉ូដែលក្នុង Admin។",
    analyzing: "កំពុងវិភាគសំឡេង...",
    wish_submitted: "បានផ្ញើសំណើបទចម្រៀងរួចរាល់!",
    saved: "បានរក្សាទុក!",
    empty_list: "មិនទាន់មានទិន្នន័យទេ។",
    stat_today: "វិភាគថ្ងៃនេះ",
    stat_total: "បទសរុប",
    stat_verified: "បទបញ្ជាក់រួច",
    stat_pending: "សំណើរង់ចាំ",
    stat_latency: "ល្បឿនមធ្យម",
    stat_staff: "ក្រុមការងារ",
  },
};

const state = {
  lang: localStorage.getItem("ksae_lang") || "km",
  selectedFile: null,
  analysis: null,
  mode: "basic",
  instrument: "both",
  timelineView: "bars",
  capoShift: 0,
  mediaUrl: null,
  isVideo: false,
  hasMedia: false,
  previewChord: null,
  lastDiagramChord: null,
  loopA: null,
  loopB: null,
  metronome: false,
  lastBeatIdx: -1,
  audioCtx: null,
  health: null,
  user: null,
  editingAnalysis: null,
  rafId: null,
};

const $ = (id) => document.getElementById(id);

function t(key) {
  return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
}

function showToast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.toggle("error", isError);
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 3400);
}

function applyLanguage(lang) {
  state.lang = lang;
  localStorage.setItem("ksae_lang", lang);
  document.documentElement.lang = lang;
  document.querySelectorAll(".lang-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.lang === lang);
  });
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (I18N[lang][key]) el.textContent = I18N[lang][key];
  });
  renderHealthLine();
  if (state.analysis) renderAnalysis();
}

function transposeChordSymbol(sym, semitones) {
  if (!sym || sym === "N" || semitones === 0) return sym;
  const shiftNote = (note) => {
    const idx = NOTE_INDEX[note];
    if (idx === undefined) return note;
    return NOTES[((idx + semitones) % 12 + 12) % 12];
  };
  const [main, bass] = sym.split("/");
  const match = /^([A-G]#?)(.*)$/.exec(main);
  if (!match) return sym;
  const shiftedMain = shiftNote(match[1]) + match[2];
  return bass ? `${shiftedMain}/${shiftNote(bass)}` : shiftedMain;
}

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function escapeHtml(text) {
  return String(text || "").replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
  ));
}

function safeHttpUrl(raw) {
  if (!raw) return "";
  try {
    const parsed = new URL(String(raw).trim());
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : "";
  } catch {
    return "";
  }
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, { credentials: "same-origin", ...options });
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof data === "object" && data.detail
      ? (typeof data.detail === "string" ? data.detail : data.detail.message || JSON.stringify(data.detail))
      : String(data || res.statusText);
    const err = new Error(detail);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

/* --- Metronome Click (Web Audio API) --- */
function playBeatClick(isDownbeat) {
  try {
    if (!state.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      state.audioCtx = new Ctx();
    }
    if (state.audioCtx.state === "suspended") state.audioCtx.resume();
    const now = state.audioCtx.currentTime;
    const osc = state.audioCtx.createOscillator();
    const gain = state.audioCtx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(isDownbeat ? 1180 : 820, now);
    gain.gain.setValueAtTime(isDownbeat ? 0.16 : 0.09, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.045);
    osc.connect(gain);
    gain.connect(state.audioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.05);
  } catch {
    // ignore audio context block
  }
}

/* --- Navigation --- */
function switchView(viewName) {
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  const target = $(`view-${viewName}`);
  if (target) target.classList.add("active");
  if (viewName === "library") loadVerifiedSongs();
  if (viewName === "wishes") loadPublicWishes();
  if (viewName === "admin") refreshAdminView();
}

/* --- Health & Quota --- */
async function refreshStatus() {
  try {
    state.health = await apiFetch("/health");
    renderHealthLine();
  } catch {
    // ignore transient offline error
  }
  try {
    const q = await apiFetch("/api/quota");
    if (q.unlimited) {
      $("analyze-quota-text").textContent = t("unlimited");
      $("wish-quota-text").textContent = t("unlimited");
    } else {
      $("analyze-quota-text").textContent = `${q.analyze.remaining} / ${q.analyze.limit}`;
      $("wish-quota-text").textContent = `${q.wish.remaining} / ${q.wish.limit}`;
    }
  } catch {
    // ignore
  }
}

function renderHealthLine() {
  const line = $("model-status-line");
  if (!state.health) return;
  if (state.health.model_loaded) {
    const ver = state.health.active_version || "local";
    line.innerHTML = `<span class="pill pill-ok">${t("model_ready")}: ${ver}</span>`
      + `<span class="muted">Engine: <strong>${state.health.default_engine}</strong></span>`;
  } else {
    line.innerHTML = `<span class="pill pill-warn">${t("model_missing")}</span>`;
  }
}

/* --- Media & Upload --- */
function setSelectedFile(file) {
  state.selectedFile = file;
  $("upload-filename").textContent = `${file.name} (${(file.size / 1e6).toFixed(2)} MB)`;
  $("btn-analyze").disabled = false;
}

function activeMediaEl() {
  return state.isVideo ? $("mv-player") : $("audio-player");
}

function attachMediaSource(url, isVideo) {
  if (state.mediaUrl) URL.revokeObjectURL(state.mediaUrl);
  state.mediaUrl = url;
  state.isVideo = isVideo;
  state.hasMedia = Boolean(url);
  const audioEl = $("audio-player");
  const videoEl = $("mv-player");
  const noteEl = $("sheet-only-note");
  audioEl.pause();
  videoEl.pause();
  if (!url) {
    audioEl.classList.add("hidden");
    videoEl.classList.add("hidden");
    noteEl.classList.remove("hidden");
    return;
  }
  noteEl.classList.add("hidden");
  if (isVideo) {
    audioEl.classList.add("hidden");
    videoEl.classList.remove("hidden");
    videoEl.src = url;
  } else {
    videoEl.classList.add("hidden");
    audioEl.classList.remove("hidden");
    audioEl.src = url;
  }
}

function clearLoop() {
  state.loopA = null;
  state.loopB = null;
  $("loop-readout").textContent = "Off";
  $("waveform-loop").classList.add("hidden");
}

function renderLoopBand() {
  const dur = (state.analysis && state.analysis.duration) || 0;
  const band = $("waveform-loop");
  if (state.loopA === null && state.loopB === null) {
    $("loop-readout").textContent = "Off";
    band.classList.add("hidden");
    return;
  }
  if (state.loopA !== null && state.loopB === null) {
    $("loop-readout").textContent = `A ${formatTime(state.loopA)} – …`;
    band.classList.add("hidden");
    return;
  }
  const a = Math.min(state.loopA, state.loopB);
  const b = Math.max(state.loopA, state.loopB);
  $("loop-readout").textContent = `${formatTime(a)} – ${formatTime(b)}`;
  if (dur > 0) {
    band.style.left = `${(a / dur) * 100}%`;
    band.style.width = `${Math.max(1, ((b - a) / dur) * 100)}%`;
    band.classList.remove("hidden");
  }
}

async function runAnalysis() {
  if (!state.selectedFile) return;
  const btn = $("btn-analyze");
  btn.disabled = true;
  btn.textContent = t("analyzing");
  try {
    const fd = new FormData();
    fd.append("file", state.selectedFile);
    const data = await apiFetch("/analyze", { method: "POST", body: fd });
    state.analysis = data;
    state.capoShift = 0;
    state.previewChord = null;
    clearLoop();
    const isVideo = /\.(mp4|mov|mkv|webm|m4v)$/i.test(state.selectedFile.name);
    attachMediaSource(URL.createObjectURL(state.selectedFile), isVideo);
    $("song-title-badge").textContent = state.selectedFile.name;
    renderAnalysis();
    refreshStatus();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = t("btn_analyze");
  }
}

function synthDemoWav() {
  const sr = 22050;
  const prog = [
    { start: 0, end: 2, notes: [], basic: "N", rich: "N", root: null, quality: null, bass: null },
    { start: 2, end: 4, notes: [48, 60, 64, 67], basic: "C", rich: "C", root: "C", quality: "maj", bass: "C" },
    { start: 4, end: 6, notes: [47, 59, 62, 67], basic: "G", rich: "G/B", root: "G", quality: "maj", bass: "B" },
    { start: 6, end: 8, notes: [45, 57, 60, 64, 67], basic: "Am", rich: "Am7", root: "A", quality: "min7", bass: "A" },
    { start: 8, end: 10, notes: [43, 55, 59, 64], basic: "Em", rich: "Em/G", root: "E", quality: "min", bass: "G" },
    { start: 10, end: 12, notes: [41, 53, 57, 60, 64], basic: "F", rich: "Fmaj7", root: "F", quality: "maj7", bass: "F" },
    { start: 12, end: 14, notes: [40, 52, 55, 60], basic: "C", rich: "C/E", root: "C", quality: "maj", bass: "E" },
    { start: 14, end: 16, notes: [38, 50, 53, 57, 60], basic: "Dm", rich: "Dm7", root: "D", quality: "min7", bass: "D" },
    { start: 16, end: 18, notes: [43, 55, 59, 62, 65], basic: "G", rich: "G7", root: "G", quality: "7", bass: "G" },
  ];
  const totalSamples = sr * 18;
  const pcm = new Float32Array(totalSamples);
  for (const seg of prog) {
    if (!seg.notes.length) continue;
    const s0 = seg.start * sr;
    const s1 = seg.end * sr;
    for (let i = s0; i < s1; i++) {
      const localT = (i - s0) / sr;
      const env = Math.min(1, localT * 20) * Math.exp(-localT * 0.8);
      let v = 0;
      for (const midi of seg.notes) {
        const hz = 440 * Math.pow(2, (midi - 69) / 12);
        v += Math.sin(2 * Math.PI * hz * (i / sr));
      }
      pcm[i] = (v / seg.notes.length) * 0.35 * env;
    }
  }
  const buf = new ArrayBuffer(44 + totalSamples * 2);
  const view = new DataView(buf);
  const writeStr = (off, str) => { for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + totalSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, totalSamples * 2, true);
  for (let i = 0; i < totalSamples; i++) {
    view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, pcm[i])) * 32767, true);
  }
  const waveform = [];
  const bins = 90;
  const step = Math.floor(totalSamples / bins);
  for (let b = 0; b < bins; b++) {
    let peak = 0;
    for (let k = b * step; k < (b + 1) * step; k++) peak = Math.max(peak, Math.abs(pcm[k]));
    waveform.push(Number((peak / 0.35).toFixed(3)));
  }
  const chords = prog.map((p, idx) => ({
    start: p.start, end: p.end, basic: p.basic, rich: p.rich,
    root: p.root, quality: p.quality, bass: p.bass, confidence: 0.96, bar: idx,
  }));
  return {
    blob: new Blob([buf], { type: "audio/wav" }),
    analysis: {
      schema_version: "1.0",
      engine: { name: "ksae-tone", version: "demo" },
      duration: 18.0,
      audio: { duration: 18.0, music_start: 2.0, music_end: 18.0, bpm: 120.0, time_signature: 4, key: { tonic: "C", mode: "major", label: "C" }, tuning_cents: 0.0 },
      capo_suggestions: [
        { capo: 0, play_key: "C", open_chord_ratio: 1.0, difficulty: "easy" },
        { capo: 5, play_key: "G", open_chord_ratio: 1.0, difficulty: "easy" },
      ],
      unique_chords: { basic: ["C", "G", "Am", "Em", "F", "Dm"], rich: ["C", "G/B", "Am7", "Em/G", "Fmaj7", "C/E", "Dm7", "G7"] },
      beats: Array.from({ length: 32 }, (_, i) => ({ time: 2 + i * 0.5, bar: Math.floor(i / 4) + 1, beat: (i % 4) + 1 })),
      waveform,
      chords,
    },
  };
}

function loadDemoSong() {
  const { blob, analysis } = synthDemoWav();
  state.analysis = analysis;
  state.capoShift = 0;
  state.previewChord = null;
  clearLoop();
  attachMediaSource(URL.createObjectURL(blob), false);
  $("song-title-badge").textContent = "Khmer Ballad Demo (C – G/B – Am7 – Fmaj7)";
  renderAnalysis();
}

/* --- Diagrams & Player Rendering --- */
function chordLabel(seg) {
  const raw = state.mode === "rich" ? seg.rich : seg.basic;
  return transposeChordSymbol(raw, state.capoShift);
}

function chordAtTime(tSec) {
  const chords = (state.analysis && state.analysis.chords) || [];
  for (let i = 0; i < chords.length; i++) {
    if (tSec >= chords[i].start && tSec < chords[i].end) return chords[i];
  }
  return chords.length ? chords[chords.length - 1] : null;
}

function renderDiagrams(symbol) {
  if (!window.KsaeDiagrams) return;
  const display = symbol || "N";
  if (state.lastDiagramChord === `${state.instrument}:${display}`) return;
  state.lastDiagramChord = `${state.instrument}:${display}`;

  const guitarSlot = $("guitar-diagram");
  const pianoSlot = $("piano-diagram");
  const showGuitar = state.instrument === "both" || state.instrument === "guitar";
  const showPiano = state.instrument === "both" || state.instrument === "piano";
  guitarSlot.classList.toggle("hidden", !showGuitar);
  pianoSlot.classList.toggle("hidden", !showPiano);
  if (showGuitar) guitarSlot.innerHTML = window.KsaeDiagrams.renderGuitarSVG(display);
  if (showPiano) pianoSlot.innerHTML = window.KsaeDiagrams.renderPianoSVG(display);
}

function buildBars(data) {
  const beats = data.beats || [];
  if (beats.length >= 4) {
    const byBar = new Map();
    beats.forEach((b, idx) => {
      if (!byBar.has(b.bar)) byBar.set(b.bar, []);
      const seg = chordAtTime(b.time + 0.02);
      byBar.get(b.bar).push({
        beatIdx: idx,
        time: b.time,
        beat: b.beat,
        chord: seg ? chordLabel(seg) : "N",
      });
    });
    return Array.from(byBar.entries()).map(([bar, slots]) => ({ bar, slots }));
  }
  // Fallback when no beats were detected: synthesize 4-slot bars per chord segment.
  return (data.chords || []).map((seg, idx) => ({
    bar: idx + 1,
    slots: [0, 1, 2, 3].map((k) => ({
      beatIdx: idx * 4 + k,
      time: seg.start + ((seg.end - seg.start) * k) / 4,
      beat: k + 1,
      chord: chordLabel(seg),
    })),
  }));
}

function renderAnalysis() {
  const data = state.analysis;
  if (!data) return;
  $("player-workspace").classList.remove("hidden");
  $("capo-readout").textContent = state.capoShift > 0 ? `+${state.capoShift}` : String(state.capoShift);
  state.lastDiagramChord = null;

  const audio = data.audio || {};
  const pills = [];
  if (audio.key) pills.push(`<span class="pill pill-teal">Key: ${transposeChordSymbol(audio.key.label, state.capoShift)}</span>`);
  if (audio.bpm) pills.push(`<span class="pill">${audio.bpm} BPM</span>`);
  if (data.engine && data.engine.version) pills.push(`<span class="pill">${data.engine.version}</span>`);
  $("song-meta-pills").innerHTML = pills.join("");

  const skipBtn = $("btn-skip-intro");
  if (state.hasMedia && audio.music_start && audio.music_start >= 1.5) {
    skipBtn.classList.remove("hidden");
    skipBtn.dataset.jump = String(audio.music_start);
  } else {
    skipBtn.classList.add("hidden");
  }

  // Capo suggestions
  const chips = (data.capo_suggestions || []).map((c) => {
    const label = c.capo === 0 ? `Open (${c.play_key || ""})` : `Capo ${c.capo} (${c.play_key || ""})`;
    return `<button type="button" class="capo-chip" data-capo="${-c.capo}">${label}</button>`;
  });
  $("capo-chips").innerHTML = chips.join("");
  document.querySelectorAll(".capo-chip").forEach((chip) => {
    chip.onclick = () => {
      state.capoShift = Number(chip.dataset.capo);
      state.previewChord = null;
      renderAnalysis();
    };
  });

  // Unique chords palette (clickable for diagram preview)
  const seen = new Set();
  const uniques = [];
  for (const seg of data.chords || []) {
    const sym = chordLabel(seg);
    if (sym !== "N" && !seen.has(sym)) {
      seen.add(sym);
      uniques.push(sym);
    }
  }
  $("unique-chords-list").innerHTML = uniques
    .map((u) => `<button type="button" class="palette-item${state.previewChord === u ? " selected" : ""}" data-sym="${escapeHtml(u)}">${escapeHtml(u)}</button>`)
    .join("") || `<span class="muted">N</span>`;
  document.querySelectorAll(".palette-item").forEach((item) => {
    item.onclick = () => {
      state.previewChord = item.dataset.sym;
      document.querySelectorAll(".palette-item").forEach((el) => el.classList.toggle("selected", el === item));
      renderDiagrams(state.previewChord);
    };
  });

  // Waveform bars
  const wf = data.waveform || [];
  $("waveform-bars").innerHTML = wf.length
    ? wf.map((v) => `<span class="wf-bar" style="height:${Math.max(8, Math.round(v * 100))}%"></span>`).join("")
    : Array.from({ length: 60 }, () => `<span class="wf-bar" style="height:28%"></span>`).join("");
  renderLoopBand();

  // Timeline views (Bar Grid & Segments)
  const chords = data.chords || [];
  const bars = buildBars(data);
  $("timeline-count").textContent = `${bars.length} bars · ${formatTime(data.duration || 0)}`;
  $("bar-grid").classList.toggle("hidden", state.timelineView !== "bars");
  $("chord-grid").classList.toggle("hidden", state.timelineView !== "segments");

  $("bar-grid").innerHTML = bars.map((b) => {
    let prev = null;
    const cells = b.slots.map((s) => {
      const same = prev === s.chord;
      prev = s.chord;
      return `<button type="button" class="beat-slot${same ? " repeat" : ""}" data-time="${s.time}" data-bidx="${s.beatIdx}" data-sym="${escapeHtml(s.chord)}">${same ? "·" : escapeHtml(s.chord)}</button>`;
    }).join("");
    return `<div class="bar-card" data-bar="${b.bar}">
      <div class="bar-meta"><span>Bar ${b.bar}</span><span>${formatTime(b.slots[0].time)}</span></div>
      <div class="bar-beats">${cells}</div>
    </div>`;
  }).join("");
  document.querySelectorAll(".beat-slot").forEach((slot) => {
    slot.onclick = () => {
      state.previewChord = slot.dataset.sym;
      renderDiagrams(slot.dataset.sym);
      if (state.hasMedia) {
        const media = activeMediaEl();
        media.currentTime = Number(slot.dataset.time) + 0.01;
        media.play().catch(() => {});
        syncPlayhead();
      } else {
        $("chord-current").textContent = slot.dataset.sym;
      }
    };
  });

  $("chord-grid").innerHTML = chords.map((seg, idx) => `
    <button type="button" class="chord-cell" data-idx="${idx}">
      <span class="chord-sym">${escapeHtml(chordLabel(seg))}</span>
      <span class="chord-time">${formatTime(seg.start)} – ${formatTime(seg.end)}</span>
    </button>
  `).join("");
  document.querySelectorAll(".chord-cell").forEach((cell) => {
    cell.onclick = () => {
      const idx = Number(cell.dataset.idx);
      const sym = chordLabel(chords[idx]);
      state.previewChord = sym;
      renderDiagrams(sym);
      if (state.hasMedia) {
        const media = activeMediaEl();
        media.currentTime = chords[idx].start + 0.01;
        media.play().catch(() => {});
        syncPlayhead();
      } else {
        $("chord-current").textContent = sym;
        $("chord-next").textContent = idx + 1 < chords.length ? chordLabel(chords[idx + 1]) : "—";
      }
    };
  });

  if (!state.hasMedia && uniques.length) {
    renderDiagrams(state.previewChord || uniques[0]);
  }
  syncPlayhead();
  startSyncLoop();
}

function syncPlayhead() {
  if (!state.analysis) return;
  const media = activeMediaEl();
  const playing = state.hasMedia && !media.paused && !media.ended;
  let now = state.hasMedia ? (media.currentTime || 0) : 0;

  // Enforce A-B practice loop while playing
  if (playing && state.loopA !== null && state.loopB !== null) {
    const a = Math.min(state.loopA, state.loopB);
    const b = Math.max(state.loopA, state.loopB);
    if (b - a > 0.2 && (now >= b || now < a - 0.15)) {
      media.currentTime = a;
      now = a;
    }
  }

  const dur = state.analysis.duration || media.duration || 1;
  const pct = Math.max(0, Math.min(1, now / dur));
  $("waveform-playhead").style.left = `${pct * 100}%`;
  const wfBars = $("waveform-bars").children;
  const playedCount = Math.floor(pct * wfBars.length);
  for (let i = 0; i < wfBars.length; i++) {
    wfBars[i].classList.toggle("played", i <= playedCount);
  }

  const chords = state.analysis.chords || [];
  let activeIdx = -1;
  for (let i = 0; i < chords.length; i++) {
    if (now >= chords[i].start && now < chords[i].end) {
      activeIdx = i;
      break;
    }
  }
  if (activeIdx === -1 && chords.length) activeIdx = now >= dur ? chords.length - 1 : 0;

  const currentSym = activeIdx >= 0 ? chordLabel(chords[activeIdx]) : "N";
  if (playing) state.previewChord = null;
  if (state.hasMedia || !state.previewChord) {
    $("chord-current").textContent = currentSym;
    $("chord-next").textContent = activeIdx >= 0 && activeIdx + 1 < chords.length ? chordLabel(chords[activeIdx + 1]) : "—";
    renderDiagrams(state.previewChord || currentSym);
  }

  document.querySelectorAll(".chord-cell").forEach((cell, idx) => {
    cell.classList.toggle("active", idx === activeIdx);
  });

  // Beat highlight + optional metronome click
  const beats = state.analysis.beats || [];
  let activeBeat = -1;
  let activeBar = -1;
  for (let i = 0; i < beats.length; i++) {
    if (now >= beats[i].time - 0.03) {
      activeBeat = i;
      activeBar = beats[i].bar;
    } else {
      break;
    }
  }
  if (playing && state.metronome && activeBeat >= 0 && activeBeat !== state.lastBeatIdx) {
    playBeatClick(beats[activeBeat].beat === 1);
  }
  state.lastBeatIdx = activeBeat;

  document.querySelectorAll(".bar-card").forEach((card) => {
    card.classList.toggle("active", Number(card.dataset.bar) === activeBar);
  });
  document.querySelectorAll(".beat-slot").forEach((slot) => {
    slot.classList.toggle("active", Number(slot.dataset.bidx) === activeBeat);
  });
}

function startSyncLoop() {
  cancelAnimationFrame(state.rafId);
  const tick = () => {
    syncPlayhead();
    state.rafId = requestAnimationFrame(tick);
  };
  state.rafId = requestAnimationFrame(tick);
}

/* --- Public Verified Song Library --- */
async function loadVerifiedSongs() {
  const q = ($("library-search") && $("library-search").value.trim()) || "";
  const qs = q ? `?q=${encodeURIComponent(q)}` : "";
  try {
    const { songs } = await apiFetch(`/api/songs/public${qs}`);
    const grid = $("verified-songs-grid");
    if (!songs.length) {
      grid.innerHTML = `<div class="card"><p class="muted">${t("library_empty")}</p></div>`;
      return;
    }
    grid.innerHTML = songs.map((s) => {
      const richPreview = ((s.unique_chords && s.unique_chords.rich) || []).slice(0, 6);
      return `<div class="library-card">
        <div class="row-between">
          <strong>${escapeHtml(s.title)}</strong>
          <span class="pill pill-ok">Verified</span>
        </div>
        <div class="muted">${formatTime(s.duration || 0)} · ${s.key_label ? `Key ${escapeHtml(s.key_label)}` : "—"} · ${s.bpm ? `${s.bpm} BPM` : "—"}</div>
        <div class="chord-palette">${richPreview.map((c) => `<span class="pill">${escapeHtml(c)}</span>`).join("")}</div>
        <div class="row-between">
          <span class="muted">${s.reviewed_by ? `Mod: ${escapeHtml(s.reviewed_by)}` : ""}</span>
          <button type="button" class="btn btn-sm btn-primary" data-open-song="${s.id}">${t("open_sheet")}</button>
        </div>
      </div>`;
    }).join("");
    grid.querySelectorAll("[data-open-song]").forEach((btn) => {
      btn.onclick = () => openVerifiedSong(Number(btn.dataset.openSong));
    });
  } catch (err) {
    showToast(err.message, true);
  }
}

async function openVerifiedSong(analysisId) {
  try {
    const item = await apiFetch(`/api/analyses/${analysisId}`);
    state.analysis = item.result;
    state.capoShift = 0;
    state.previewChord = null;
    clearLoop();
    attachMediaSource(null, false);
    $("song-title-badge").textContent = `${item.title} (Verified)`;
    switchView("analyze");
    renderAnalysis();
  } catch (err) {
    showToast(err.message, true);
  }
}

/* --- Public Wish Queue --- */
function statusPill(status) {
  const cls = {
    pending: "pill-warn",
    approved: "pill-teal",
    completed: "pill-ok",
    rejected: "pill-danger",
    verified: "pill-ok",
    auto: "pill",
  }[status] || "pill";
  return `<span class="pill ${cls}">${status}</span>`;
}

async function loadPublicWishes() {
  try {
    const { wishes } = await apiFetch("/api/wishes/public");
    const box = $("public-wishes-list");
    if (!wishes.length) {
      box.innerHTML = `<p class="muted">${t("empty_list")}</p>`;
      return;
    }
    box.innerHTML = wishes.map((w) => `
      <div class="list-item">
        <div class="row-between">
          <strong>${escapeHtml(w.song_title)}${w.artist ? ` — <span class="muted">${escapeHtml(w.artist)}</span>` : ""}</strong>
          ${statusPill(w.status)}
        </div>
        ${w.notes ? `<div class="muted">${escapeHtml(w.notes)}</div>` : ""}
        ${w.moderator_note ? `<div class="muted"><strong>Mod:</strong> ${escapeHtml(w.moderator_note)}</div>` : ""}
      </div>
    `).join("");
  } catch (err) {
    showToast(err.message, true);
  }
}

/* --- Admin & Moderator Console --- */
async function refreshAdminView() {
  await refreshStatus();
  try {
    const { user } = await apiFetch("/api/auth/me");
    state.user = user;
    renderAuthenticatedConsole();
  } catch {
    state.user = null;
    $("staff-chip").classList.add("hidden");
    $("console-panel").classList.add("hidden");
    $("auth-panel").classList.remove("hidden");
    const needsSetup = state.health && state.health.needs_setup;
    $("setup-form").classList.toggle("hidden", !needsSetup);
    $("login-form").classList.toggle("hidden", needsSetup);
  }
}

function renderAuthenticatedConsole() {
  const user = state.user;
  $("auth-panel").classList.add("hidden");
  $("console-panel").classList.remove("hidden");
  $("staff-chip").textContent = `${user.username} (${user.role})`;
  $("staff-chip").classList.remove("hidden");
  $("console-welcome").textContent = `${user.username} · ${user.role.toUpperCase()}`;

  const isAdmin = user.role === "admin";
  document.querySelectorAll(".admin-only").forEach((el) => el.classList.toggle("hidden", !isAdmin));
  loadModWishes();
  loadModAnalyses();
  if (isAdmin) {
    loadAdminOverview();
    loadAdminSettings();
    loadAdminModels();
    loadAdminStaff();
  }
}

function switchAdminTab(tabName) {
  document.querySelectorAll(".subnav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tabName}`));
}

async function loadModWishes() {
  const filter = $("mod-wish-filter").value;
  const qs = filter ? `?status=${encodeURIComponent(filter)}` : "";
  try {
    const { wishes } = await apiFetch(`/api/mod/wishes${qs}`);
    const box = $("mod-wishes-list");
    if (!wishes.length) {
      box.innerHTML = `<p class="muted">${t("empty_list")}</p>`;
      return;
    }
    box.innerHTML = wishes.map((w) => {
      const safeLink = safeHttpUrl(w.source_url);
      return `
      <div class="list-item" data-wish-id="${w.id}">
        <div class="row-between">
          <strong>#${w.id} ${escapeHtml(w.song_title)}${w.artist ? ` — ${escapeHtml(w.artist)}` : ""}</strong>
          ${statusPill(w.status)}
        </div>
        ${safeLink ? `<a href="${escapeHtml(safeLink)}" target="_blank" rel="noopener noreferrer" class="muted">${escapeHtml(safeLink)}</a>` : ""}
        ${w.notes ? `<div class="muted">${escapeHtml(w.notes)}</div>` : ""}
        <input type="text" class="mod-note-input" value="${escapeHtml(w.moderator_note || "")}" placeholder="Moderator note...">
        <div class="row-actions">
          <button type="button" class="btn btn-sm btn-secondary" data-act="approved">Approve</button>
          <button type="button" class="btn btn-sm btn-primary" data-act="completed">Complete</button>
          <button type="button" class="btn btn-sm btn-danger" data-act="rejected">Reject</button>
        </div>
      </div>
    `;
    }).join("");
    box.querySelectorAll(".list-item").forEach((row) => {
      const id = Number(row.dataset.wishId);
      row.querySelectorAll("[data-act]").forEach((btn) => {
        btn.onclick = async () => {
          const note = row.querySelector(".mod-note-input").value;
          try {
            await apiFetch(`/api/mod/wishes/${id}`, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ status: btn.dataset.act, moderator_note: note }),
            });
            showToast(t("saved"));
            loadModWishes();
            if (state.user && state.user.role === "admin") loadAdminOverview();
          } catch (err) {
            showToast(err.message, true);
          }
        };
      });
    });
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadModAnalyses() {
  try {
    const { analyses } = await apiFetch("/api/mod/analyses");
    const box = $("mod-analyses-list");
    if (!analyses.length) {
      box.innerHTML = `<p class="muted">${t("empty_list")}</p>`;
      return;
    }
    box.innerHTML = analyses.map((a) => `
      <div class="list-item">
        <div class="row-between">
          <strong>#${a.id} ${escapeHtml(a.title)}</strong>
          ${statusPill(a.status)}
        </div>
        <div class="muted">${formatTime(a.duration)} · ${a.key_label || "—"} · ${a.bpm ? `${a.bpm} BPM` : "—"}</div>
        <div class="row-actions">
          <button type="button" class="btn btn-sm btn-ghost" data-edit-id="${a.id}">Review Chords</button>
        </div>
      </div>
    `).join("");
    box.querySelectorAll("[data-edit-id]").forEach((btn) => {
      btn.onclick = () => openChordEditor(Number(btn.dataset.editId));
    });
  } catch (err) {
    showToast(err.message, true);
  }
}

function previewStructuredChord(root, quality, bass) {
  if (!root || root === "N") return "N";
  const sym = `${root}${QUALITY_SUFFIX[quality] ?? ""}`;
  return bass && bass !== "N" && bass !== root ? `${sym}/${bass}` : sym;
}

function buildEditorRowHtml(seg) {
  const rootVal = seg.root || "N";
  const qualVal = seg.quality || "maj";
  const bassVal = seg.bass && seg.bass !== seg.root ? seg.bass : "";
  const rootOpts = ["N", ...NOTES].map((n) => `<option value="${n}"${n === rootVal ? " selected" : ""}>${n}</option>`).join("");
  const qualOpts = STRUCT_QUALITIES.map((q) => `<option value="${q}"${q === qualVal ? " selected" : ""}>${q}</option>`).join("");
  const bassOpts = `<option value="">= Root</option>` + NOTES.map((n) => `<option value="${n}"${n === bassVal ? " selected" : ""}>/${n}</option>`).join("");
  const prev = previewStructuredChord(rootVal, qualVal, bassVal || rootVal);
  return `<div class="editor-struct-row">
    <input type="number" step="0.1" min="0" class="ed-start" value="${Number(seg.start || 0).toFixed(2)}" aria-label="Start seconds">
    <input type="number" step="0.1" min="0" class="ed-end" value="${Number(seg.end || 0).toFixed(2)}" aria-label="End seconds">
    <select class="ed-root" aria-label="Root">${rootOpts}</select>
    <select class="ed-qual" aria-label="Quality"${rootVal === "N" ? " disabled" : ""}>${qualOpts}</select>
    <select class="ed-bass" aria-label="Bass"${rootVal === "N" ? " disabled" : ""}>${bassOpts}</select>
    <span class="editor-preview">${escapeHtml(prev)}</span>
    <button type="button" class="btn btn-sm btn-danger ed-del" title="Remove">×</button>
  </div>`;
}

function wireEditorRows() {
  $("editor-rows").querySelectorAll(".editor-struct-row").forEach((row) => {
    const rSel = row.querySelector(".ed-root");
    const qSel = row.querySelector(".ed-qual");
    const bSel = row.querySelector(".ed-bass");
    const prev = row.querySelector(".editor-preview");
    const update = () => {
      const isN = rSel.value === "N";
      qSel.disabled = isN;
      bSel.disabled = isN;
      prev.textContent = previewStructuredChord(rSel.value, qSel.value, bSel.value || rSel.value);
    };
    rSel.onchange = update;
    qSel.onchange = update;
    bSel.onchange = update;
    row.querySelector(".ed-del").onclick = () => row.remove();
  });
}

async function openChordEditor(analysisId) {
  try {
    const item = await apiFetch(`/api/analyses/${analysisId}`);
    state.editingAnalysis = item;
    $("editor-placeholder").classList.add("hidden");
    $("editor-body").classList.remove("hidden");
    $("btn-add-chord-row").classList.remove("hidden");
    $("editor-title").value = item.title;
    $("btn-export-lab").href = `/api/mod/analyses/${analysisId}/export.lab`;
    const chords = (item.result && item.result.chords) || [];
    $("editor-rows").innerHTML = chords.map((seg) => buildEditorRowHtml(seg)).join("");
    wireEditorRows();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadAdminOverview() {
  try {
    const data = await apiFetch("/api/admin/overview");
    const s = data.stats;
    const cards = [
      [t("stat_today"), s.today_analyses],
      [t("stat_total"), s.total_analyses],
      [t("stat_verified"), s.verified_analyses],
      [t("stat_pending"), s.pending_wishes],
      [t("stat_latency"), `${s.avg_latency_ms} ms`],
      [t("stat_staff"), s.active_staff],
    ];
    $("admin-stats-grid").innerHTML = cards.map(([label, val]) => `
      <div class="stat-card"><span class="label-caps">${label}</span><strong>${val}</strong></div>
    `).join("");
    const ota = await apiFetch("/latest.json");
    $("ota-preview").textContent = JSON.stringify(ota, null, 2);
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadAdminSettings() {
  try {
    const { settings } = await apiFetch("/api/admin/settings");
    $("set-daily-analyze").value = settings.daily_analyze_limit;
    $("set-daily-wish").value = settings.daily_wish_limit;
    $("set-default-engine").value = settings.default_engine;
    $("set-max-upload").value = settings.max_upload_mb;
    $("set-smooth").value = settings.smooth_frames;
    $("set-min-dur").value = settings.min_duration;
    $("set-bass-thresh").value = settings.bass_threshold;
    $("set-hmm-penalty").value = settings.hmm_penalty ?? 2.0;
    $("set-beat-sync").checked = settings.beat_sync !== false;
    $("set-maintenance").checked = Boolean(settings.maintenance_mode);
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadAdminModels() {
  try {
    const { models } = await apiFetch("/api/admin/models");
    const box = $("admin-models-list");
    if (!models.length) {
      box.innerHTML = `<p class="muted">${t("empty_list")}</p>`;
      return;
    }
    box.innerHTML = models.map((m) => `
      <div class="list-item">
        <div class="row-between">
          <strong>${escapeHtml(m.version)} — ${escapeHtml(m.name)}</strong>
          ${m.is_active ? `<span class="pill pill-ok">Active</span>` : `<button type="button" class="btn btn-sm btn-secondary" data-activate="${escapeHtml(m.version)}">Activate</button>`}
        </div>
        ${m.model_dir ? `<div class="muted mono">dir: ${escapeHtml(m.model_dir)}</div>` : ""}
        ${m.model_url ? `<div class="muted mono">url: ${escapeHtml(m.model_url)}</div>` : ""}
        ${m.notes ? `<div class="muted">${escapeHtml(m.notes)}</div>` : ""}
      </div>
    `).join("");
    box.querySelectorAll("[data-activate]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiFetch(`/api/admin/models/${encodeURIComponent(btn.dataset.activate)}/activate`, { method: "POST" });
          showToast(t("saved"));
          loadAdminModels();
          loadAdminOverview();
          refreshStatus();
        } catch (err) {
          showToast(err.message, true);
        }
      };
    });
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadAdminStaff() {
  try {
    const { users } = await apiFetch("/api/admin/users");
    $("admin-staff-list").innerHTML = users.map((u) => `
      <div class="list-item">
        <div class="row-between">
          <strong>${escapeHtml(u.username)} <span class="pill">${u.role}</span></strong>
          <div class="row-actions">
            ${u.active ? `<span class="pill pill-ok">Active</span>` : `<span class="pill pill-danger">Disabled</span>`}
            ${state.user && state.user.id !== u.id ? `<button type="button" class="btn btn-sm btn-ghost" data-toggle-user="${u.id}" data-active="${u.active ? "0" : "1"}">${u.active ? "Disable" : "Enable"}</button>` : ""}
          </div>
        </div>
      </div>
    `).join("");
    document.querySelectorAll("[data-toggle-user]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiFetch(`/api/admin/users/${btn.dataset.toggleUser}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ active: btn.dataset.active === "1" }),
          });
          showToast(t("saved"));
          loadAdminStaff();
        } catch (err) {
          showToast(err.message, true);
        }
      };
    });
  } catch (err) {
    showToast(err.message, true);
  }
}

/* --- Event Wiring --- */
function init() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.onclick = () => switchView(btn.dataset.view);
  });
  $("brand-link").onclick = (e) => { e.preventDefault(); switchView("analyze"); };
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.onclick = () => applyLanguage(btn.dataset.lang);
  });

  // Upload & Dropzone
  const input = $("audio-input");
  const drop = $("drop-zone");
  $("btn-choose-file").onclick = () => input.click();
  input.onchange = () => { if (input.files && input.files[0]) setSelectedFile(input.files[0]); };
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("dragover"); };
  drop.ondragleave = () => drop.classList.remove("dragover");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) setSelectedFile(e.dataTransfer.files[0]);
  };
  $("btn-analyze").onclick = runAnalysis;
  $("btn-demo").onclick = loadDemoSong;

  // Player controls
  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.onclick = () => {
      state.mode = btn.dataset.mode;
      state.previewChord = null;
      document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b === btn));
      renderAnalysis();
    };
  });
  document.querySelectorAll("[data-inst]").forEach((btn) => {
    btn.onclick = () => {
      state.instrument = btn.dataset.inst;
      state.lastDiagramChord = null;
      document.querySelectorAll("[data-inst]").forEach((b) => b.classList.toggle("active", b === btn));
      renderDiagrams(state.previewChord || $("chord-current").textContent);
    };
  });
  document.querySelectorAll("[data-tview]").forEach((btn) => {
    btn.onclick = () => {
      state.timelineView = btn.dataset.tview;
      document.querySelectorAll("[data-tview]").forEach((b) => b.classList.toggle("active", b === btn));
      $("bar-grid").classList.toggle("hidden", state.timelineView !== "bars");
      $("chord-grid").classList.toggle("hidden", state.timelineView !== "segments");
    };
  });
  $("capo-minus").onclick = () => { state.capoShift = Math.max(-6, state.capoShift - 1); state.previewChord = null; renderAnalysis(); };
  $("capo-plus").onclick = () => { state.capoShift = Math.min(6, state.capoShift + 1); state.previewChord = null; renderAnalysis(); };
  $("capo-reset").onclick = () => { state.capoShift = 0; state.previewChord = null; renderAnalysis(); };
  document.querySelectorAll("[data-speed]").forEach((btn) => {
    btn.onclick = () => {
      const rate = Number(btn.dataset.speed);
      $("audio-player").playbackRate = rate;
      $("mv-player").playbackRate = rate;
      document.querySelectorAll("[data-speed]").forEach((b) => b.classList.toggle("active", b === btn));
    };
  });

  // A-B Practice Loop & Metronome
  $("btn-loop-a").onclick = () => {
    if (!state.hasMedia) return;
    state.loopA = activeMediaEl().currentTime || 0;
    renderLoopBand();
  };
  $("btn-loop-b").onclick = () => {
    if (!state.hasMedia) return;
    state.loopB = activeMediaEl().currentTime || 0;
    if (state.loopA === null) state.loopA = 0;
    renderLoopBand();
  };
  $("btn-loop-clear").onclick = clearLoop;
  $("toggle-metronome").onchange = (e) => {
    state.metronome = e.target.checked;
    state.lastBeatIdx = -1;
  };

  $("btn-skip-intro").onclick = () => {
    if (!state.hasMedia) return;
    const jump = Number($("btn-skip-intro").dataset.jump || 0);
    const media = activeMediaEl();
    media.currentTime = jump;
    media.play().catch(() => {});
  };
  $("btn-download-json").onclick = () => {
    if (!state.analysis) return;
    const blob = new Blob([JSON.stringify(state.analysis, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "ksae-tone-chords.json";
    a.click();
  };
  $("waveform-wrap").onclick = (e) => {
    if (!state.analysis || !state.hasMedia) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    activeMediaEl().currentTime = frac * (state.analysis.duration || 0);
    syncPlayhead();
  };

  // Verified Song Library search
  $("btn-library-search").onclick = loadVerifiedSongs;
  $("library-search").onkeydown = (e) => { if (e.key === "Enter") loadVerifiedSongs(); };

  // Song Wishes
  $("wish-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/wishes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          song_title: $("wish-song-title").value,
          artist: $("wish-artist").value,
          source_url: $("wish-url").value,
          requester_name: $("wish-requester").value,
          notes: $("wish-notes").value,
          language: state.lang,
        }),
      });
      $("wish-form").reset();
      showToast(t("wish_submitted"));
      loadPublicWishes();
      refreshStatus();
    } catch (err) {
      showToast(err.message, true);
    }
  };
  $("btn-refresh-wishes").onclick = loadPublicWishes;

  // Auth & Console
  $("setup-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/auth/setup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: $("setup-username").value, password: $("setup-password").value }),
      });
      showToast(t("saved"));
      refreshAdminView();
    } catch (err) {
      showToast(err.message, true);
    }
  };
  $("login-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: $("login-username").value, password: $("login-password").value }),
      });
      refreshAdminView();
    } catch (err) {
      showToast(err.message, true);
    }
  };
  $("btn-logout").onclick = async () => {
    await apiFetch("/api/auth/logout", { method: "POST" });
    state.user = null;
    refreshAdminView();
  };

  document.querySelectorAll(".subnav-btn").forEach((btn) => {
    btn.onclick = () => switchAdminTab(btn.dataset.tab);
  });
  $("mod-wish-filter").onchange = loadModWishes;
  $("btn-refresh-analyses").onclick = loadModAnalyses;

  $("btn-add-chord-row").onclick = () => {
    const rows = $("editor-rows").querySelectorAll(".editor-struct-row");
    const lastEnd = rows.length ? Number(rows[rows.length - 1].querySelector(".ed-end").value) : 0;
    const wrapper = document.createElement("div");
    wrapper.innerHTML = buildEditorRowHtml({ start: lastEnd, end: lastEnd + 2, root: "C", quality: "maj", bass: "C" });
    $("editor-rows").appendChild(wrapper.firstElementChild);
    wireEditorRows();
  };

  $("btn-save-verified").onclick = async () => {
    if (!state.editingAnalysis) return;
    const rows = Array.from($("editor-rows").querySelectorAll(".editor-struct-row"));
    const updated = rows.map((row) => {
      const start = Number(row.querySelector(".ed-start").value || 0);
      const end = Number(row.querySelector(".ed-end").value || 0);
      const root = row.querySelector(".ed-root").value;
      const quality = row.querySelector(".ed-qual").value;
      const bass = row.querySelector(".ed-bass").value;
      if (root === "N") {
        return { start, end, basic: "N", rich: "N", root: null, quality: null, bass: null };
      }
      return {
        start,
        end,
        root,
        quality,
        bass: bass || root,
        basic: root + (["min", "min7", "dim", "dim7", "hdim7", "min6"].includes(quality) ? "m" : ""),
        rich: previewStructuredChord(root, quality, bass || root),
      };
    });
    try {
      await apiFetch(`/api/mod/analyses/${state.editingAnalysis.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: $("editor-title").value, status: "verified", chords: updated }),
      });
      showToast(t("saved"));
      loadModAnalyses();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  $("settings-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/admin/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          daily_analyze_limit: Number($("set-daily-analyze").value),
          daily_wish_limit: Number($("set-daily-wish").value),
          default_engine: $("set-default-engine").value,
          max_upload_mb: Number($("set-max-upload").value),
          smooth_frames: Number($("set-smooth").value),
          min_duration: Number($("set-min-dur").value),
          bass_threshold: Number($("set-bass-thresh").value),
          hmm_penalty: Number($("set-hmm-penalty").value),
          beat_sync: $("set-beat-sync").checked,
          maintenance_mode: $("set-maintenance").checked,
        }),
      });
      showToast(t("saved"));
      refreshStatus();
      loadAdminOverview();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  $("model-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/admin/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version: $("model-version").value,
          name: $("model-name").value,
          model_dir: $("model-dir").value,
          model_url: $("model-url").value,
          config_url: $("model-config-url").value,
          sha256: $("model-sha256").value,
          notes: $("model-notes").value,
          activate: $("model-activate").checked,
        }),
      });
      $("model-form").reset();
      showToast(t("saved"));
      loadAdminModels();
      loadAdminOverview();
      refreshStatus();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  $("staff-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/admin/users", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: $("staff-username").value,
          password: $("staff-password").value,
          role: $("staff-role").value,
        }),
      });
      $("staff-form").reset();
      showToast(t("saved"));
      loadAdminStaff();
    } catch (err) {
      showToast(err.message, true);
    }
  };

  applyLanguage(state.lang);
  refreshStatus();
}

document.addEventListener("DOMContentLoaded", init);

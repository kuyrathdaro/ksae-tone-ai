/* Zero-dependency SVG Guitar Fretboard & Piano Keyboard chord visualizers for Ksae Tone. */

(function (global) {
  const NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const FLAT_TO_SHARP = { Db: "C#", Eb: "D#", Gb: "F#", Ab: "G#", Bb: "A#", Cb: "B", Fb: "E" };
  const NOTE_PC = Object.fromEntries(NOTES.map((n, i) => [n, i]));

  const QUALITY_INTERVALS = {
    "": [0, 4, 7],
    maj: [0, 4, 7],
    m: [0, 3, 7],
    min: [0, 3, 7],
    "7": [0, 4, 7, 10],
    maj7: [0, 4, 7, 11],
    m7: [0, 3, 7, 10],
    min7: [0, 3, 7, 10],
    sus2: [0, 2, 7],
    sus4: [0, 5, 7],
    dim: [0, 3, 6],
    dim7: [0, 3, 6, 9],
    m7b5: [0, 3, 6, 10],
    hdim7: [0, 3, 6, 10],
    aug: [0, 4, 8],
    "6": [0, 4, 7, 9],
    m6: [0, 3, 7, 9],
    min6: [0, 3, 7, 9],
  };

  // Standard 6-string tuning (low E to high E): -1 = muted, 0 = open, >0 = fret.
  const OPEN_VOICINGS = {
    C: [-1, 3, 2, 0, 1, 0],
    Cm: [-1, 3, 5, 5, 4, 3],
    C7: [-1, 3, 2, 3, 1, 0],
    Cmaj7: [-1, 3, 2, 0, 0, 0],
    Cm7: [-1, 3, 5, 3, 4, 3],
    Csus2: [-1, 3, 0, 0, 1, 3],
    Csus4: [-1, 3, 3, 0, 1, 1],
    C6: [-1, 3, 2, 2, 1, 0],
    "C/E": [0, 3, 2, 0, 1, 0],
    "C/G": [3, 3, 2, 0, 1, 0],
    D: [-1, -1, 0, 2, 3, 2],
    Dm: [-1, -1, 0, 2, 3, 1],
    D7: [-1, -1, 0, 2, 1, 2],
    Dmaj7: [-1, -1, 0, 2, 2, 2],
    Dm7: [-1, -1, 0, 2, 1, 1],
    Dsus2: [-1, -1, 0, 2, 3, 0],
    Dsus4: [-1, -1, 0, 2, 3, 3],
    D6: [-1, -1, 0, 2, 0, 2],
    Dm6: [-1, -1, 0, 2, 0, 1],
    "D/F#": [2, 0, 0, 2, 3, 2],
    "Dm/C": [-1, 3, 0, 2, 3, 1],
    "Dm7/C": [-1, 3, 0, 2, 1, 1],
    E: [0, 2, 2, 1, 0, 0],
    Em: [0, 2, 2, 0, 0, 0],
    E7: [0, 2, 0, 1, 0, 0],
    Emaj7: [0, 2, 1, 1, 0, 0],
    Em7: [0, 2, 2, 0, 3, 0],
    Esus4: [0, 2, 2, 2, 0, 0],
    E6: [0, 2, 2, 1, 2, 0],
    Em6: [0, 2, 2, 0, 2, 0],
    "Em/G": [3, 2, 2, 0, 0, 0],
    "E/G#": [4, 2, 2, 1, 0, 0],
    F: [1, 3, 3, 2, 1, 1],
    Fm: [1, 3, 3, 1, 1, 1],
    F7: [1, 3, 1, 2, 1, 1],
    Fmaj7: [-1, -1, 3, 2, 1, 0],
    Fm7: [1, 3, 1, 1, 1, 1],
    "F/C": [-1, 3, 3, 2, 1, 1],
    "F/A": [-1, 0, 3, 2, 1, 1],
    "Fmaj7/C": [-1, 3, 3, 2, 1, 0],
    G: [3, 2, 0, 0, 0, 3],
    Gm: [3, 5, 5, 3, 3, 3],
    G7: [3, 2, 0, 0, 0, 1],
    Gmaj7: [3, 2, 0, 0, 0, 2],
    Gm7: [3, 5, 3, 3, 3, 3],
    Gsus2: [3, 0, 0, 0, 3, 3],
    Gsus4: [3, 3, 0, 0, 1, 3],
    G6: [3, 2, 0, 0, 0, 0],
    "G/B": [-1, 2, 0, 0, 3, 3],
    "G/F": [1, 2, 0, 0, 0, 3],
    A: [-1, 0, 2, 2, 2, 0],
    Am: [-1, 0, 2, 2, 1, 0],
    A7: [-1, 0, 2, 0, 2, 0],
    Amaj7: [-1, 0, 2, 1, 2, 0],
    Am7: [-1, 0, 2, 0, 1, 0],
    Asus2: [-1, 0, 2, 2, 0, 0],
    Asus4: [-1, 0, 2, 2, 3, 0],
    A6: [-1, 0, 2, 2, 2, 2],
    Am6: [-1, 0, 2, 2, 1, 2],
    "Am/G": [3, 0, 2, 2, 1, 0],
    "Am7/G": [3, 0, 2, 0, 1, 0],
    "A/C#": [-1, 4, 2, 2, 2, 0],
    B: [-1, 2, 4, 4, 4, 2],
    Bm: [-1, 2, 4, 4, 3, 2],
    B7: [-1, 2, 1, 2, 0, 2],
    Bm7: [-1, 2, 4, 2, 3, 2],
    Bmaj7: [-1, 2, 4, 3, 4, 2],
    Bdim: [-1, 2, 3, 4, 3, -1],
    Bm7b5: [-1, 2, 3, 2, 3, -1],
  };

  // Movable E-root (string 6) and A-root (string 5) barre templates relative to root fret.
  const E_SHAPES = {
    "": [0, 2, 2, 1, 0, 0],
    m: [0, 2, 2, 0, 0, 0],
    "7": [0, 2, 0, 1, 0, 0],
    maj7: [0, -1, 1, 1, 0, -1],
    m7: [0, 2, 0, 0, 0, 0],
    sus2: [0, 2, 4, 4, 0, 0],
    sus4: [0, 2, 2, 2, 0, 0],
    dim: [0, 1, 2, 0, -1, -1],
    dim7: [0, -1, -1, 0, -1, -1],
    m7b5: [0, -1, 0, 0, -1, -1],
    aug: [0, 3, 2, 1, 1, 0],
    "6": [0, 2, 2, 1, 2, 0],
    m6: [0, 2, 2, 0, 2, 0],
  };

  const A_SHAPES = {
    "": [-1, 0, 2, 2, 2, 0],
    m: [-1, 0, 2, 2, 1, 0],
    "7": [-1, 0, 2, 0, 2, 0],
    maj7: [-1, 0, 2, 1, 2, 0],
    m7: [-1, 0, 2, 0, 1, 0],
    sus2: [-1, 0, 2, 2, 0, 0],
    sus4: [-1, 0, 2, 2, 3, 0],
    dim: [-1, 0, 1, 2, 1, -1],
    dim7: [-1, 0, 1, 2, 1, 2],
    m7b5: [-1, 0, 1, 0, 1, -1],
    aug: [-1, 0, 3, 2, 2, 1],
    "6": [-1, 0, 2, 2, 2, 2],
    m6: [-1, 0, 2, 2, 1, 2],
  };

  function normalizeNote(n) {
    if (!n) return null;
    return FLAT_TO_SHARP[n] || n;
  }

  function parseDisplayChord(symbol) {
    if (!symbol || symbol === "N") return null;
    const [main, bassRaw] = symbol.split("/");
    const match = /^([A-G][#b]?)(.*)$/.exec(main.trim());
    if (!match) return null;
    const root = normalizeNote(match[1]);
    if (!(root in NOTE_PC)) return null;
    const suffix = match[2] || "";
    const bass = bassRaw ? normalizeNote(bassRaw.trim()) : root;
    return {
      symbol,
      root,
      suffix,
      bass: bass && bass in NOTE_PC ? bass : root,
    };
  }

  function getGuitarVoicing(symbol) {
    const parsed = parseDisplayChord(symbol);
    if (!parsed) return null;
    const exactKey = parsed.bass !== parsed.root
      ? `${parsed.root}${parsed.suffix}/${parsed.bass}`
      : `${parsed.root}${parsed.suffix}`;
    if (OPEN_VOICINGS[exactKey]) return OPEN_VOICINGS[exactKey];

    const baseKey = `${parsed.root}${parsed.suffix}`;
    if (OPEN_VOICINGS[baseKey]) return OPEN_VOICINGS[baseKey];

    const rootPc = NOTE_PC[parsed.root];
    const eFret = (rootPc - NOTE_PC.E + 12) % 12 || 12;
    const aFret = (rootPc - NOTE_PC.A + 12) % 12 || 12;
    const useA = aFret <= eFret && A_SHAPES[parsed.suffix];
    const template = useA
      ? A_SHAPES[parsed.suffix]
      : (E_SHAPES[parsed.suffix] || E_SHAPES[""]);
    const shift = useA ? aFret : eFret;
    return template.map((f) => (f < 0 ? -1 : f + shift));
  }

  function renderGuitarSVG(symbol) {
    const frets = getGuitarVoicing(symbol);
    const width = 168;
    const height = 166;
    if (!frets) {
      return `<svg viewBox="0 0 ${width} ${height}" class="diagram-svg" aria-label="No chord">
        <rect x="8" y="8" width="${width - 16}" height="${height - 16}" rx="10" fill="#f2ebe0" stroke="#e5dccf"/>
        <text x="${width / 2}" y="${height / 2 + 5}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="16" font-weight="700" fill="#686057">N (Rest)</text>
      </svg>`;
    }

    const played = frets.filter((f) => f > 0);
    const maxFret = played.length ? Math.max(...played) : 4;
    const minFret = played.length ? Math.min(...played) : 1;
    const baseFret = maxFret <= 4 ? 1 : minFret;

    const left = 28;
    const top = 34;
    const cols = 6;
    const rows = 4;
    const colGap = 22;
    const rowGap = 25;
    const gridW = (cols - 1) * colGap;
    const gridH = rows * rowGap;

    const parts = [];
    parts.push(`<text x="${left + gridW / 2}" y="15" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="13" font-weight="700" fill="#1c1917">${symbol}</text>`);

    // Nut or base fret marker
    if (baseFret === 1) {
      parts.push(`<rect x="${left - 1}" y="${top - 3}" width="${gridW + 2}" height="5" rx="2" fill="#1c1917"/>`);
    } else {
      parts.push(`<text x="${left - 9}" y="${top + rowGap * 0.65}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" fill="#686057">${baseFret}fr</text>`);
    }

    // Horizontal fret lines
    for (let r = 0; r <= rows; r++) {
      const y = top + r * rowGap;
      parts.push(`<line x1="${left}" y1="${y}" x2="${left + gridW}" y2="${y}" stroke="#cfc3b2" stroke-width="1.3"/>`);
    }
    // Vertical string lines
    for (let c = 0; c < cols; c++) {
      const x = left + c * colGap;
      parts.push(`<line x1="${x}" y1="${top}" x2="${x}" y2="${top + gridH}" stroke="#9e9283" stroke-width="${c < 3 ? 1.5 : 1.1}"/>`);
    }

    // Find lowest sounded string (bass note)
    const bassString = frets.findIndex((f) => f >= 0);

    // Optional barre indicator when >= 3 strings share baseFret
    const atBase = frets.map((f, idx) => (f === baseFret ? idx : -1)).filter((i) => i >= 0);
    if (baseFret > 1 && atBase.length >= 3) {
      const x0 = left + atBase[0] * colGap;
      const x1 = left + atBase[atBase.length - 1] * colGap;
      const y = top + rowGap * 0.5;
      parts.push(`<line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" stroke="#b8501a" stroke-width="12" stroke-linecap="round" opacity="0.28"/>`);
    }

    // Dots, open O, muted X
    const stringNames = ["E", "A", "D", "G", "B", "e"];
    frets.forEach((fret, idx) => {
      const x = left + idx * colGap;
      parts.push(`<text x="${x}" y="${top + gridH + 17}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#686057">${stringNames[idx]}</text>`);
      if (fret < 0) {
        parts.push(`<text x="${x}" y="${top - 8}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" font-weight="700" fill="#8f8579">×</text>`);
      } else if (fret === 0) {
        const stroke = idx === bassString ? "#1b6b68" : "#686057";
        parts.push(`<circle cx="${x}" cy="${top - 12}" r="4.2" fill="none" stroke="${stroke}" stroke-width="1.8"/>`);
      } else {
        const rel = fret - baseFret + 1;
        if (rel >= 1 && rel <= rows) {
          const y = top + (rel - 0.5) * rowGap;
          const fill = idx === bassString ? "#1b6b68" : "#b8501a";
          parts.push(`<circle cx="${x}" cy="${y}" r="6.8" fill="${fill}"/>`);
        }
      }
    });

    return `<svg viewBox="0 0 ${width} ${height}" class="diagram-svg" role="img" aria-label="Guitar chord ${symbol}">${parts.join("")}</svg>`;
  }

  function renderPianoSVG(symbol) {
    const parsed = parseDisplayChord(symbol);
    const width = 264;
    const height = 104;
    const whitePcs = [0, 2, 4, 5, 7, 9, 11];
    const blackOffsets = [
      { pc: 1, afterWhite: 0 },
      { pc: 3, afterWhite: 1 },
      { pc: 6, afterWhite: 3 },
      { pc: 8, afterWhite: 4 },
      { pc: 10, afterWhite: 5 },
    ];
    const whiteW = 18;
    const whiteH = 74;
    const blackW = 11;
    const blackH = 46;
    const left = 6;
    const top = 22;

    const activeUpper = new Set();
    let bassKey = -1;
    if (parsed) {
      const rootPc = NOTE_PC[parsed.root];
      const bassPc = NOTE_PC[parsed.bass];
      const intervals = QUALITY_INTERVALS[parsed.suffix] || QUALITY_INTERVALS[""];
      bassKey = bassPc; // Lower octave (0..11)
      intervals.forEach((semi) => {
        const key = 12 + ((rootPc + semi) % 12);
        activeUpper.add(key);
      });
    }

    const parts = [];
    parts.push(`<text x="${width / 2}" y="14" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12" font-weight="700" fill="#1c1917">${parsed ? symbol : "N (Rest)"}</text>`);

    // 2 octaves of white keys (14 keys)
    for (let oct = 0; oct < 2; oct++) {
      whitePcs.forEach((pc, idx) => {
        const key = oct * 12 + pc;
        const x = left + (oct * 7 + idx) * whiteW;
        let fill = "#ffffff";
        if (key === bassKey) fill = "#1b6b68";
        else if (activeUpper.has(key)) fill = "#d96b27";
        parts.push(`<rect x="${x}" y="${top}" width="${whiteW}" height="${whiteH}" rx="2" fill="${fill}" stroke="#cfc3b2" stroke-width="1"/>`);
      });
    }

    // 2 octaves of black keys (10 keys)
    for (let oct = 0; oct < 2; oct++) {
      blackOffsets.forEach(({ pc, afterWhite }) => {
        const key = oct * 12 + pc;
        const x = left + (oct * 7 + afterWhite + 1) * whiteW - blackW / 2;
        let fill = "#231f1c";
        if (key === bassKey) fill = "#1b6b68";
        else if (activeUpper.has(key)) fill = "#b8501a";
        parts.push(`<rect x="${x}" y="${top}" width="${blackW}" height="${blackH}" rx="2" fill="${fill}" stroke="#1c1917" stroke-width="0.8"/>`);
      });
    }

    return `<svg viewBox="0 0 ${width} ${height}" class="diagram-svg piano-svg" role="img" aria-label="Piano chord ${symbol || "N"}">${parts.join("")}</svg>`;
  }

  global.KsaeDiagrams = {
    parseDisplayChord,
    getGuitarVoicing,
    renderGuitarSVG,
    renderPianoSVG,
  };
})(window);

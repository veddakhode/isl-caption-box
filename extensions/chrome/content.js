/**
 * ISL Caption Box — Content Script (YouTube & HTML5 Video)
 * MIT License — Copyright (c) 2026 isl-caption-box contributors
 *
 * Captures live/VOD captions from:
 *   1. YouTube player captions (.ytp-caption-segment via MutationObserver + SPA hooks)
 *   2. Generic HTML5 <video> <track> cuechange events
 *
 * Translates via optional local Pipeline API (POST /api/plan relayed through background.js)
 * with a graceful 2s timeout fallback to the built-in offline engine:
 *   - Unicode Indic script detector across 11+ Indic script blocks (22 scheduled languages + EN)
 *   - Rule-based English -> ISL [TIME]+[TOPIC]+S+O+V+[NEG/WH] reorderer + NMM tagger
 *
 * Security: renders all caption & gloss text exclusively via textContent (never innerHTML).
 */

(() => {
  'use strict';

  if (window.__ISL_CAPTION_BOX_LOADED__) {
    return;
  }
  window.__ISL_CAPTION_BOX_LOADED__ = true;

  const DEFAULT_SETTINGS = Object.freeze({
    enabled: true,
    useApi: true,
    apiBase: 'http://127.0.0.1:8000',
    studioUrl: 'http://127.0.0.1:5173/?export=1',
    size: 'M',
    showAvatarFrame: false,
    showNmm: true,
    position: null,
  });

  const NMM_LABELS = Object.freeze({
    neutral: 'Neutral',
    topic: 'Topic · Brow Raise',
    yn_question: 'Y/N Q · Brows Up',
    wh_question: 'WH Q · Brow Furrow',
    negation: 'Negation · Head Shake',
  });

  const LANGUAGE_LABELS = Object.freeze({
    eng_Latn: 'English',
    asm_Beng: 'Assamese',
    ben_Beng: 'Bengali',
    brx_Deva: 'Bodo',
    doi_Deva: 'Dogri',
    guj_Gujr: 'Gujarati',
    hin_Deva: 'Hindi',
    kan_Knda: 'Kannada',
    kas_Arab: 'Kashmiri (Arabic)',
    gom_Deva: 'Konkani',
    mai_Deva: 'Maithili',
    mal_Mlym: 'Malayalam',
    mni_Mtei: 'Manipuri (Meitei)',
    mni_Beng: 'Manipuri (Bengali)',
    mar_Deva: 'Marathi',
    npi_Deva: 'Nepali',
    ory_Orya: 'Odia',
    pan_Guru: 'Punjabi',
    san_Deva: 'Sanskrit',
    sat_Olck: 'Santali',
    snd_Arab: 'Sindhi (Arabic)',
    snd_Deva: 'Sindhi (Devanagari)',
    tam_Taml: 'Tamil',
    tel_Telu: 'Telugu',
    urd_Arab: 'Urdu',
  });

  // ---------------------------------------------------------------------------
  // Offline Unicode Indic Script Detector (mirrors packages/pipeline/translate.py)
  // ---------------------------------------------------------------------------

  const STRIP_PUNCT_RE = /[\u0964\u0965,;:!?"'“”‘’()[\]{}؟۔]+/g;

  const MARATHI_WORDS = new Set(['आहे', 'आहेत', 'नाही', 'तुम्ही', 'आम्ही', 'आपण', 'कसे', 'कसा', 'काय', 'कुठे', 'माझे', 'तुमचे', 'आणि', 'मध्ये', 'झाले', 'करतो', 'करते', 'होय']);
  const NEPALI_WORDS = new Set(['छ', 'छन्', 'छैन', 'हो', 'हुनुहुन्छ', 'तपाईं', 'तपाई', 'म', 'राम्रो', 'कस्तो', 'गर्छु', 'गर्नुहुन्छ', 'बाट', 'तथा', 'पनि', 'अनि', 'सन्चै', 'नमस्ते']);
  const NEPALI_EXCLUSIVE = new Set(['छ', 'छन्', 'छैन', 'हुनुहुन्छ', 'तपाईं', 'तपाई', 'कस्तो', 'गर्छु', 'सन्चै', 'राम्रो']);
  const SANSKRIT_WORDS = new Set(['अस्ति', 'सन्ति', 'नमः', 'भवान्', 'भवति', 'अहम्', 'किम्', 'इति', 'एव', 'गच्छति', 'पठति', 'कुत्र', 'मम', 'तव', 'सर्वे', 'शुभम्', 'धन्यवादाः']);
  const MAITHILI_WORDS = new Set(['अछि', 'छथि', 'अहाँ', 'केना', 'नहि', 'छै', 'अहाँक', 'हमर', 'कोना']);
  const KONKANI_WORDS = new Set(['आसा', 'हांव', 'तूं', 'बरो', 'बरें', 'कशें', 'कितें', 'देव', 'मोग', 'आयलां']);
  const DOGRI_WORDS = new Set(['तुस', 'अऊं', 'नेईं', 'केह्', 'शैल', 'आक्खना', 'तुंदे', 'कुत्थै', 'कित्थै']);
  const BODO_WORDS = new Set(['दं', 'गैया', 'आं', 'नों', 'खुलुमबाय', 'मोजां', 'जादों', 'मा', 'बिजाब']);
  const SINDHI_DEVA_WORDS = new Set(['आहिन', 'मूं', 'तव्हां', 'तहां', 'छा', 'आह्यां']);
  const HINDI_WORDS = new Set(['है', 'हैं', 'हूँ', 'हूं', 'था', 'थी', 'थे', 'मैं', 'हम', 'आप', 'तुम', 'यह', 'वह', 'क्या', 'कहाँ', 'कहां', 'कैसे', 'कब', 'क्यों', 'कौन', 'नहीं', 'हाँ', 'हां', 'मेरा', 'आपका', 'तुम्हारा', 'जा', 'रहा', 'रही', 'रहे', 'के', 'की', 'का', 'को', 'से', 'में', 'पर', 'और', 'कल', 'आज', 'नमस्ते', 'धन्यवाद', 'शुक्रिया']);
  const ASSAMESE_WORDS = new Set(['মই', 'আপুনি', 'নমস্কাৰ', 'কেনেকুৱা', 'ভাল', 'নহয়', 'কৰি', 'আছে', 'আগন্তুক', 'ধন্যবাদ']);
  const MANIPURI_BENG_WORDS = new Set(['খুরুমজরি', 'নহাক', 'কদাইদা', 'লৈ', 'ঙসি', 'হয়েং', 'ঐ', 'ঐহাক']);
  const BENGALI_WORDS = new Set(['আমি', 'আপনি', 'তুমি', 'কেমন', 'আছেন', 'ভালো', 'নমস্কার', 'ধন্যবাদ', 'হ্যাঁ', 'কোথায়', 'কবে', 'কেন', 'আগামীকাল', 'আজ', 'কি', 'কী', 'স্কুলে', 'যাব', 'আছি']);
  const KASHMIRI_ARAB_WORDS = new Set(['کٲشُر', 'تُہؠ', 'بہٕ', 'کیاہ', 'چھُ', 'آداب']);

  function tokenizeScriptWords(text) {
    return text.replace(STRIP_PUNCT_RE, ' ').split(/\s+/).filter(Boolean);
  }

  function detectLanguageOffline(text) {
    const sample = String(text || '').trim();
    if (!sample) {
      return { code: 'eng_Latn', label: 'English', isIndic: false };
    }

    const counts = {
      latin: 0,
      devanagari: 0,
      bengali: 0,
      tamil: 0,
      telugu: 0,
      gujarati: 0,
      kannada: 0,
      malayalam: 0,
      gurmukhi: 0,
      odia: 0,
      arabic: 0,
      ol_chiki: 0,
      meetei: 0,
    };

    for (const ch of sample) {
      const cp = ch.codePointAt(0);
      if ((cp >= 0x0041 && cp <= 0x005a) || (cp >= 0x0061 && cp <= 0x007a)) {
        counts.latin += 1;
      } else if ((cp >= 0x0900 && cp <= 0x097f) || (cp >= 0xa8e0 && cp <= 0xa8ff)) {
        if (ch !== '।' && ch !== '॥') counts.devanagari += 1;
      } else if (cp >= 0x0980 && cp <= 0x09ff) {
        counts.bengali += 1;
      } else if (cp >= 0x0b80 && cp <= 0x0bff) {
        counts.tamil += 1;
      } else if (cp >= 0x0c00 && cp <= 0x0c7f) {
        counts.telugu += 1;
      } else if (cp >= 0x0a80 && cp <= 0x0aff) {
        counts.gujarati += 1;
      } else if (cp >= 0x0c80 && cp <= 0x0cff) {
        counts.kannada += 1;
      } else if (cp >= 0x0d00 && cp <= 0x0d7f) {
        counts.malayalam += 1;
      } else if (cp >= 0x0a00 && cp <= 0x0a7f) {
        counts.gurmukhi += 1;
      } else if (cp >= 0x0b00 && cp <= 0x0b7f) {
        counts.odia += 1;
      } else if (cp >= 0x1c50 && cp <= 0x1c7f) {
        counts.ol_chiki += 1;
      } else if ((cp >= 0xabc0 && cp <= 0xabff) || (cp >= 0xaae0 && cp <= 0xaaff)) {
        counts.meetei += 1;
      } else if (
        (cp >= 0x0600 && cp <= 0x06ff) ||
        (cp >= 0x0750 && cp <= 0x077f) ||
        (cp >= 0xfb50 && cp <= 0xfdff) ||
        (cp >= 0xfe70 && cp <= 0xfeff)
      ) {
        if (ch !== '،' && ch !== '؛' && ch !== '؟' && ch !== '۔') counts.arabic += 1;
      }
    }

    let dominant = 'latin';
    let maxCount = 0;
    for (const [script, count] of Object.entries(counts)) {
      if (count > maxCount) {
        dominant = script;
        maxCount = count;
      }
    }

    if (maxCount === 0 || dominant === 'latin') {
      return { code: 'eng_Latn', label: 'English', isIndic: false };
    }

    const directMap = {
      tamil: 'tam_Taml',
      telugu: 'tel_Telu',
      gujarati: 'guj_Gujr',
      kannada: 'kan_Knda',
      malayalam: 'mal_Mlym',
      gurmukhi: 'pan_Guru',
      odia: 'ory_Orya',
      ol_chiki: 'sat_Olck',
      meetei: 'mni_Mtei',
    };

    let code = directMap[dominant] || 'eng_Latn';
    if (dominant === 'devanagari') {
      code = disambiguateDevanagari(sample);
    } else if (dominant === 'bengali') {
      code = disambiguateBengali(sample);
    } else if (dominant === 'arabic') {
      code = disambiguateArabic(sample);
    }

    return {
      code,
      label: LANGUAGE_LABELS[code] || code,
      isIndic: code !== 'eng_Latn',
    };
  }

  function disambiguateDevanagari(text) {
    if (/[ॻॼॾॿ]/.test(text)) return 'snd_Deva';
    const words = tokenizeScriptWords(text);
    const scores = {
      hin_Deva: 0,
      mar_Deva: 0,
      npi_Deva: 0,
      san_Deva: 0,
      mai_Deva: 0,
      gom_Deva: 0,
      doi_Deva: 0,
      brx_Deva: 0,
      snd_Deva: 0,
    };
    if (text.includes('ळ')) scores.mar_Deva += 3;
    if (text.includes('ः')) scores.san_Deva += 2;
    if (text.includes('्') && /(म्|न्|त्)$/.test(text.trim())) scores.san_Deva += 2;

    for (const w of words) {
      if (HINDI_WORDS.has(w)) scores.hin_Deva += 2;
      if (MARATHI_WORDS.has(w)) scores.mar_Deva += 3;
      if (NEPALI_WORDS.has(w)) scores.npi_Deva += NEPALI_EXCLUSIVE.has(w) ? 3 : 2;
      if (SANSKRIT_WORDS.has(w)) scores.san_Deva += 3;
      if (MAITHILI_WORDS.has(w)) scores.mai_Deva += 4;
      if (KONKANI_WORDS.has(w)) scores.gom_Deva += 4;
      if (DOGRI_WORDS.has(w)) scores.doi_Deva += 4;
      if (BODO_WORDS.has(w)) scores.brx_Deva += 4;
      if (SINDHI_DEVA_WORDS.has(w)) scores.snd_Deva += 4;
    }

    let best = 'hin_Deva';
    let bestScore = scores.hin_Deva;
    for (const [lang, score] of Object.entries(scores)) {
      if (score > bestScore) {
        best = lang;
        bestScore = score;
      }
    }
    return best;
  }

  function disambiguateBengali(text) {
    if (/[ৰৱ]/.test(text)) return 'asm_Beng';
    const words = tokenizeScriptWords(text);
    let asm = 0;
    let mni = 0;
    let ben = 0;
    for (const w of words) {
      if (ASSAMESE_WORDS.has(w)) asm += 3;
      if (MANIPURI_BENG_WORDS.has(w)) mni += 4;
      if (BENGALI_WORDS.has(w)) ben += 2;
    }
    if (mni > Math.max(asm, ben) && mni > 0) return 'mni_Beng';
    if (asm > ben && asm > 0) return 'asm_Beng';
    return 'ben_Beng';
  }

  function disambiguateArabic(text) {
    if (/[ٻڀٿٽٺڄڃڇڌڊڍڦڳڱڻ]/.test(text)) return 'snd_Arab';
    if (/[ۄۆؠٲٳࢠ]/.test(text)) return 'kas_Arab';
    const words = tokenizeScriptWords(text);
    for (const w of words) {
      if (KASHMIRI_ARAB_WORDS.has(w)) return 'kas_Arab';
    }
    return 'urd_Arab';
  }

  // ---------------------------------------------------------------------------
  // Offline Rule-Based English -> ISL Reorderer + NMM Tagger (mirrors gloss.py)
  // ---------------------------------------------------------------------------

  const CONTRACTIONS = [
    [/\bwon['’]t\b/gi, 'will not'],
    [/\bcan['’]t\b/gi, 'can not'],
    [/\bcannot\b/gi, 'can not'],
    [/\bshan['’]t\b/gi, 'shall not'],
    [/\bdon['’]t\b/gi, 'do not'],
    [/\bdoesn['’]t\b/gi, 'does not'],
    [/\bdidn['’]t\b/gi, 'did not'],
    [/\bisn['’]t\b/gi, 'is not'],
    [/\baren['’]t\b/gi, 'are not'],
    [/\bwasn['’]t\b/gi, 'was not'],
    [/\bweren['’]t\b/gi, 'were not'],
    [/\bhaven['’]t\b/gi, 'have not'],
    [/\bhasn['’]t\b/gi, 'has not'],
    [/\bhadn['’]t\b/gi, 'had not'],
    [/\bwouldn['’]t\b/gi, 'would not'],
    [/\bcouldn['’]t\b/gi, 'could not'],
    [/\bshouldn['’]t\b/gi, 'should not'],
    [/\bi['’]m\b/gi, 'i am'],
    [/\byou['’]re\b/gi, 'you are'],
    [/\bwe['’]re\b/gi, 'we are'],
    [/\bthey['’]re\b/gi, 'they are'],
    [/\bhe['’]s\b/gi, 'he is'],
    [/\bshe['’]s\b/gi, 'she is'],
    [/\bit['’]s\b/gi, 'it is'],
    [/\bwhat['’]s\b/gi, 'what is'],
    [/\bwhere['’]s\b/gi, 'where is'],
    [/\bwho['’]s\b/gi, 'who is'],
    [/\bwhen['’]s\b/gi, 'when is'],
    [/\bwhy['’]s\b/gi, 'why is'],
    [/\bhow['’]s\b/gi, 'how is'],
    [/\blet['’]s\b/gi, 'let us'],
    [/\bi['’]ll\b/gi, 'i will'],
    [/\byou['’]ll\b/gi, 'you will'],
    [/\bwe['’]ll\b/gi, 'we will'],
    [/\bthey['’]ll\b/gi, 'they will'],
    [/\bi['’]ve\b/gi, 'i have'],
    [/\byou['’]ve\b/gi, 'you have'],
    [/\bwe['’]ve\b/gi, 'we have'],
    [/\bthey['’]ve\b/gi, 'they have'],
    [/\bdont\b/gi, 'do not'],
    [/\bdoesnt\b/gi, 'does not'],
    [/\bdidnt\b/gi, 'did not'],
    [/\bcant\b/gi, 'can not'],
  ];

  const WORD_RE = /[^\s,;:.!?।॥؟۔()[\]{}"'“”‘’]+/gu;

  const ARTICLES = new Set(['a', 'an', 'the']);
  const COPULAS = new Set(['is', 'am', 'are', 'was', 'were', 'be', 'been', 'being']);
  const DO_AUX = new Set(['do', 'does', 'did']);
  const MODAL_AUX = new Set(['will', 'shall', 'would', 'could', 'should', 'may', 'might']);
  const HAVE_AUX = new Set(['have', 'has', 'had']);
  const STRIP_PREPS = new Set(['to', 'of']);
  const LEADING_YN_AUX = new Set([...COPULAS, ...DO_AUX, ...MODAL_AUX, 'can', 'have', 'has', 'had']);

  const TIME_WORDS = new Set([
    'YESTERDAY', 'TOMORROW', 'TODAY', 'TONIGHT', 'NOW', 'LATER', 'MORNING', 'AFTERNOON',
    'EVENING', 'NIGHT', 'WEEK', 'MONTH', 'YEAR', 'SOON', 'ALWAYS', 'BEFORE', 'AFTER',
    'EARLY', 'LATE', 'MONDAY', 'TUESDAY', 'WEDNESDAY', 'THURSDAY', 'FRIDAY', 'SATURDAY', 'SUNDAY',
  ]);
  const TIME_MODIFIERS = new Set(['NEXT', 'LAST', 'THIS', 'EVERY', 'RIGHT']);
  const WH_WORDS = new Set(['WHO', 'WHAT', 'WHERE', 'WHEN', 'WHY', 'HOW', 'WHICH']);
  const NEG_WORDS = new Set(['NOT', 'NEVER', 'NO', 'NONE', 'NOBODY', 'NOTHING', 'NOWHERE', 'NEITHER']);
  const SUBJECT_PRONOUNS = new Set(['I', 'YOU', 'WE', 'THEY', 'HE', 'SHE', 'IT']);

  const COMMON_VERBS = new Set([
    'GO', 'COME', 'EAT', 'DRINK', 'SEE', 'WATCH', 'LOOK', 'HEAR', 'LISTEN', 'SPEAK', 'TALK',
    'SAY', 'TELL', 'ASK', 'ANSWER', 'LEARN', 'TEACH', 'STUDY', 'READ', 'WRITE', 'WORK', 'PLAY',
    'WALK', 'RUN', 'SIT', 'STAND', 'SLEEP', 'WAKE', 'BUY', 'SELL', 'GIVE', 'TAKE', 'BRING',
    'SEND', 'GET', 'MAKE', 'BUILD', 'OPEN', 'CLOSE', 'START', 'BEGIN', 'STOP', 'END', 'FINISH',
    'WAIT', 'HELP', 'NEED', 'WANT', 'LIKE', 'LOVE', 'HATE', 'KNOW', 'UNDERSTAND', 'THINK',
    'REMEMBER', 'FORGET', 'MEET', 'LIVE', 'STAY', 'CALL', 'SHOW', 'USE', 'FIND', 'MOVE',
    'TURN', 'DRIVE', 'TRAVEL', 'VISIT', 'COOK', 'CLEAN', 'WASH', 'SING', 'DANCE', 'SMILE',
    'LAUGH', 'CRY', 'FEEL', 'TRY', 'KEEP', 'PUT', 'HOLD', 'PUSH', 'PULL', 'CUT', 'CHOOSE',
    'CHECK', 'FOLLOW', 'PAY', 'SIGN', 'TYPE', 'SHARE', 'CREATE', 'CHANGE', 'SAVE', 'LEAVE',
    'ARRIVE', 'ENTER', 'EXIT', 'JOIN', 'WIN', 'LOSE', 'PASS', 'FAIL', 'BORROW', 'LEND', 'WEAR',
    'FIX', 'BREAK', 'HAVE', 'CAN',
  ]);

  const IRREGULAR_LEMMAS = {
    going: 'GO', went: 'GO', gone: 'GO', goes: 'GO',
    coming: 'COME', came: 'COME', comes: 'COME',
    eating: 'EAT', ate: 'EAT', eaten: 'EAT',
    drinking: 'DRINK', drank: 'DRINK', drunk: 'DRINK',
    seeing: 'SEE', saw: 'SEE', seen: 'SEE',
    buying: 'BUY', bought: 'BUY', selling: 'SELL', sold: 'SELL',
    giving: 'GIVE', gave: 'GIVE', given: 'GIVE',
    taking: 'TAKE', took: 'TAKE', taken: 'TAKE',
    making: 'MAKE', made: 'MAKE', bringing: 'BRING', brought: 'BRING',
    sending: 'SEND', sent: 'SEND', getting: 'GET', got: 'GET', gotten: 'GET',
    running: 'RUN', ran: 'RUN', sitting: 'SIT', sat: 'SIT',
    standing: 'STAND', stood: 'STAND', sleeping: 'SLEEP', slept: 'SLEEP',
    speaking: 'SPEAK', spoke: 'SPEAK', spoken: 'SPEAK',
    saying: 'SAY', said: 'SAY', telling: 'TELL', told: 'TELL',
    knowing: 'KNOW', knew: 'KNOW', known: 'KNOW',
    thinking: 'THINK', thought: 'THINK',
    writing: 'WRITE', wrote: 'WRITE', written: 'WRITE',
    reading: 'READ', learning: 'LEARN', learned: 'LEARN', learnt: 'LEARN',
    teaching: 'TEACH', taught: 'TEACH',
    studying: 'STUDY', studied: 'STUDY', studies: 'STUDY',
    working: 'WORK', worked: 'WORK', walking: 'WALK', walked: 'WALK',
    finding: 'FIND', found: 'FIND', feeling: 'FEEL', felt: 'FEEL',
    leaving: 'LEAVE', left: 'LEAVE', meeting: 'MEET', met: 'MEET',
    paying: 'PAY', paid: 'PAY', keeping: 'KEEP', kept: 'KEEP',
    building: 'BUILD', built: 'BUILD',
    understanding: 'UNDERSTAND', understood: 'UNDERSTAND',
    hearing: 'HEAR', heard: 'HEAR', winning: 'WIN', won: 'WIN',
    losing: 'LOSE', lost: 'LOSE', breaking: 'BREAK', broke: 'BREAK', broken: 'BREAK',
    choosing: 'CHOOSE', chose: 'CHOOSE', chosen: 'CHOOSE',
    forgetting: 'FORGET', forgot: 'FORGET', forgotten: 'FORGET',
    having: 'HAVE', has: 'HAVE', had: 'HAVE', cannot: 'NOT',
    children: 'CHILD', people: 'PERSON', men: 'MAN', women: 'WOMAN',
    feet: 'FOOT', teeth: 'TOOTH', mice: 'MOUSE',
    better: 'GOOD', best: 'GOOD', worse: 'BAD', worst: 'BAD',
    thanks: 'THANK', thank: 'THANK', thanking: 'THANK', thanked: 'THANK',
    hi: 'HELLO', hey: 'HELLO', greetings: 'HELLO',
  };

  const PROTECT_ING = new Set([
    'ring', 'sing', 'bring', 'king', 'wing', 'thing', 'string', 'spring', 'morning', 'evening',
    'nothing', 'something', 'everything', 'anything', 'during', 'ceiling', 'building', 'feeling', 'meeting',
  ]);
  const RESTORE_E_ING = new Set([
    'mak', 'com', 'writ', 'giv', 'tak', 'liv', 'lov', 'mov', 'us', 'hop', 'clos', 'chang', 'sav',
    'leav', 'driv', 'smil', 'danc', 'typ', 'shar', 'creat', 'arriv', 'choos', 'los', 'bor', 'car', 'hat',
  ]);
  const PROTECT_ED = new Set([
    'bed', 'red', 'led', 'fed', 'need', 'feed', 'seed', 'speed', 'hundred', 'tired', 'excited', 'interested',
  ]);
  const RESTORE_E_ED = new Set([
    'lik', 'lov', 'liv', 'clos', 'typ', 'mov', 'chang', 'sav', 'smil', 'danc', 'shar', 'creat',
    'arriv', 'us', 'hop', 'car', 'hat', 'invit', 'decid',
  ]);
  const PROTECT_S = new Set([
    'this', 'his', 'yes', 'us', 'as', 'is', 'was', 'has', 'does', 'always', 'plus', 'news', 'class',
    'glass', 'bus', 'gas', 'dress', 'boss', 'pass', 'cross', 'address', 'progress', 'across', 'thanks',
    'please', 'because', 'house', 'close', 'these', 'those', 'whose', 'course', 'else', 'india',
  ]);

  function isAsciiWord(word) {
    return Boolean(word) && /^[A-Za-z'’-]+$/.test(word);
  }

  function lemmatizeWord(word) {
    const cleaned = word.replace(/^[.,!?;:()[\]{}"'“”‘’।॥؟۔]+|[.,!?;:()[\]{}"'“”‘’।॥؟۔]+$/g, '');
    if (!cleaned) return '';
    if (!isAsciiWord(cleaned)) return cleaned;

    const lower = cleaned.toLowerCase();
    if (Object.prototype.hasOwnProperty.call(IRREGULAR_LEMMAS, lower)) {
      return IRREGULAR_LEMMAS[lower];
    }
    const upper = lower.toUpperCase();
    if (
      TIME_WORDS.has(upper) ||
      WH_WORDS.has(upper) ||
      NEG_WORDS.has(upper) ||
      ['i', 'you', 'me', 'my', 'your', 'we', 'our', 'they', 'their', 'he', 'she', 'it'].includes(lower)
    ) {
      return upper;
    }
    if (cleaned === cleaned.toUpperCase() && cleaned.length >= 2 && cleaned.length <= 5) {
      return cleaned;
    }

    if (lower.length > 4 && lower.endsWith('ing') && !PROTECT_ING.has(lower)) {
      const stem = lower.slice(0, -3);
      if (stem.length >= 3 && stem[stem.length - 1] === stem[stem.length - 2] && !'slz'.includes(stem[stem.length - 1])) {
        return stem.slice(0, -1).toUpperCase();
      }
      if (RESTORE_E_ING.has(stem)) return `${stem}E`.toUpperCase();
      return stem.toUpperCase();
    }

    if (lower.length > 3 && lower.endsWith('ed') && !PROTECT_ED.has(lower)) {
      if (lower.endsWith('ied') && lower.length > 4) return `${lower.slice(0, -3)}Y`.toUpperCase();
      const stem = lower.slice(0, -2);
      if (stem.length >= 3 && stem[stem.length - 1] === stem[stem.length - 2] && !'slz'.includes(stem[stem.length - 1])) {
        return stem.slice(0, -1).toUpperCase();
      }
      if (RESTORE_E_ED.has(stem)) return `${stem}E`.toUpperCase();
      return stem.toUpperCase();
    }

    if (lower.length > 3 && lower.endsWith('s') && !lower.endsWith('ss') && !PROTECT_S.has(lower)) {
      if (lower.endsWith('ies') && lower.length > 4) return `${lower.slice(0, -3)}Y`.toUpperCase();
      if (/(ches|shes|xes|zes|oes)$/.test(lower) && lower.length > 4) return lower.slice(0, -2).toUpperCase();
      if (lower.endsWith('es') && lower[lower.length - 3] === 's') return lower.slice(0, -2).toUpperCase();
      if (!/(us|is|as)$/.test(lower)) return lower.slice(0, -1).toUpperCase();
    }

    return upper;
  }

  function looksLikeVerb(rawLower, lemma) {
    if (COMMON_VERBS.has(lemma)) return true;
    if (rawLower.endsWith('ing') && !PROTECT_ING.has(rawLower) && rawLower.length > 4) return true;
    if (rawLower.endsWith('ed') && !PROTECT_ED.has(rawLower) && rawLower.length > 4) return true;
    return false;
  }

  function detectTopicPrefix(expanded) {
    const commaIdx = expanded.indexOf(',');
    if (commaIdx === -1) return { topicWords: [], bodyText: expanded };
    let left = expanded.slice(0, commaIdx).trim();
    const right = expanded.slice(commaIdx + 1).trim();
    const rightWords = right.match(WORD_RE) || [];
    if (!left || rightWords.length === 0) return { topicWords: [], bodyText: expanded };
    const firstRight = rightWords[0].toLowerCase();
    if (!['i', 'you', 'we', 'they', 'he', 'she'].includes(firstRight)) {
      return { topicWords: [], bodyText: expanded };
    }
    if (/^(?:as for|regarding|about)\s+/i.test(left)) {
      left = left.replace(/^(?:as for|regarding|about)\s+/i, '').trim();
      return { topicWords: left.match(WORD_RE) || [], bodyText: right };
    }
    const leftWords = left.match(WORD_RE) || [];
    if (leftWords.length >= 1 && leftWords.length <= 3) {
      const firstLemma = lemmatizeWord(leftWords[0]);
      if (['HELLO', 'YES', 'NO', 'PLEASE', 'SORRY', 'THANK'].includes(firstLemma) || TIME_WORDS.has(firstLemma)) {
        return { topicWords: [], bodyText: expanded };
      }
      return { topicWords: leftWords, bodyText: right };
    }
    return { topicWords: [], bodyText: expanded };
  }

  function applySov(core) {
    if (core.length < 3) return core;
    const startIdx = SUBJECT_PRONOUNS.has(core[0].lemma) ? 1 : 0;
    let verbIdx = -1;
    for (let i = startIdx; i < core.length - 1; i += 1) {
      if (core[i].looksVerb && core[i].lemma !== 'GOOD' && core[i].lemma !== 'BAD') {
        if (['HELLO', 'PLEASE', 'SORRY', 'WELCOME', 'THANK'].includes(core[i].lemma)) {
          continue;
        }
        verbIdx = i;
        break;
      }
    }
    if (verbIdx === -1) return core;
    const subjectPart = core.slice(0, verbIdx);
    const verbItem = core[verbIdx];
    const rest = core.slice(verbIdx + 1);
    return rest.length > 0 ? [...subjectPart, ...rest, verbItem] : core;
  }

  function glossOffline(text, detected) {
    const rawStripped = String(text || '').trim();
    const lang = detected || detectLanguageOffline(rawStripped);

    let expanded = rawStripped;
    for (const [pattern, replacement] of CONTRACTIONS) {
      expanded = expanded.replace(pattern, replacement);
    }

    const hasQmark = /[?؟]$/.test(rawStripped);
    const { topicWords, bodyText } = detectTopicPrefix(expanded);
    const bodyWords = bodyText.match(WORD_RE) || [];
    if (topicWords.length === 0 && bodyWords.length === 0) {
      return {
        sourceLanguage: lang.code,
        sourceLanguageLabel: lang.label,
        translationBackend: 'offline_ext',
        englishText: rawStripped,
        glossTokens: [],
        nmmMarkers: ['neutral'],
        warnings: [],
      };
    }

    const allWords = [
      ...topicWords.map((w) => ({ w, isTopic: true })),
      ...bodyWords.map((w) => ({ w, isTopic: false })),
    ];
    const leadingLower = bodyWords.length > 0 ? bodyWords[0].toLowerCase() : '';
    const startsWithAux = LEADING_YN_AUX.has(leadingLower);

    const filtered = [];
    for (let i = 0; i < allWords.length; i += 1) {
      const { w, isTopic } = allWords[i];
      const lower = w.toLowerCase();
      if (ARTICLES.has(lower) || COPULAS.has(lower) || STRIP_PREPS.has(lower) || DO_AUX.has(lower) || MODAL_AUX.has(lower)) {
        continue;
      }
      if (HAVE_AUX.has(lower)) {
        const nextLower = i + 1 < allWords.length ? allWords[i + 1].w.toLowerCase() : '';
        if (nextLower === 'not' || nextLower === 'never' || nextLower === 'been' || (nextLower.endsWith('ed') && !PROTECT_ED.has(nextLower))) {
          continue;
        }
      }
      const lemma = lemmatizeWord(w);
      if (!lemma) continue;
      if (lower === 'can' && i + 1 < allWords.length) {
        const nextLemma = lemmatizeWord(allWords[i + 1].w);
        if (COMMON_VERBS.has(nextLemma) && (i === 0 || (i === 1 && ['i', 'you', 'we', 'they', 'he', 'she'].includes(allWords[0].w.toLowerCase())))) {
          continue;
        }
      }
      filtered.push({
        sourceWord: w,
        lemma,
        rawLower: lower,
        looksVerb: looksLikeVerb(lower, lemma),
        isTopic,
      });
    }

    const timeSlot = [];
    const topicSlot = [];
    const coreSlot = [];
    const negSlot = [];
    const whSlot = [];

    for (let i = 0; i < filtered.length; i += 1) {
      const item = filtered[i];
      if (item.isTopic) {
        topicSlot.push(item);
      } else if (WH_WORDS.has(item.lemma)) {
        whSlot.push(item);
      } else if (NEG_WORDS.has(item.lemma)) {
        negSlot.push(item);
      } else if (TIME_MODIFIERS.has(item.lemma) && i + 1 < filtered.length && TIME_WORDS.has(filtered[i + 1].lemma)) {
        timeSlot.push(item, filtered[i + 1]);
        i += 1;
      } else if (TIME_WORDS.has(item.lemma)) {
        timeSlot.push(item);
      } else {
        coreSlot.push(item);
      }
    }

    const reorderedCore = applySov(coreSlot);
    const hasWh = whSlot.length > 0;
    const hasNeg = negSlot.length > 0;
    const hasYn = (hasQmark || startsWithAux) && !hasWh;
    const hasTopic = topicSlot.length > 0 || timeSlot.length > 0;

    const nmmMarkers = [];
    if (hasTopic) nmmMarkers.push('topic');
    if (hasNeg) nmmMarkers.push('negation');
    if (hasWh) nmmMarkers.push('wh_question');
    else if (hasYn) nmmMarkers.push('yn_question');
    if (nmmMarkers.length === 0) nmmMarkers.push('neutral');

    const baseNmm = hasWh ? 'wh_question' : hasYn ? 'yn_question' : 'neutral';
    const glossTokens = [];

    const pushToken = (item, type, nmm) => {
      const ascii = isAsciiWord(item.lemma);
      glossTokens.push({
        gloss: item.lemma,
        token_type: !ascii && type === 'sign' ? 'fingerspell' : type,
        source_word: item.sourceWord,
        pose_source: ascii ? 'procedural_baseline' : 'fingerspell_placeholder',
        nmm,
      });
    };

    for (const item of timeSlot) pushToken(item, 'time', 'topic');
    for (const item of topicSlot) pushToken(item, 'topic', 'topic');
    reorderedCore.forEach((item, idx) => {
      const tokNmm = hasNeg && baseNmm === 'neutral' && idx === reorderedCore.length - 1 && item.looksVerb ? 'negation' : baseNmm;
      pushToken(item, 'sign', tokNmm);
    });
    for (const item of negSlot) pushToken(item, 'neg', 'negation');
    for (const item of whSlot) pushToken(item, 'wh', 'wh_question');

    const warnings = lang.isIndic
      ? [`Detected ${lang.label} offline — start local API (127.0.0.1:8000) for full 22-language translation.`]
      : [];

    return {
      sourceLanguage: lang.code,
      sourceLanguageLabel: lang.label,
      translationBackend: 'offline_ext',
      englishText: rawStripped,
      glossTokens,
      nmmMarkers,
      warnings,
    };
  }

  // ---------------------------------------------------------------------------
  // Rolling Auto-Caption Deduplicator (YouTube two-line rolling overlap)
  // ---------------------------------------------------------------------------

  class RollingCaptionDeduper {
    constructor() {
      this.reset();
    }

    reset() {
      this.lastRaw = '';
      this.lastTokens = [];
      this.lastUpdateMs = 0;
    }

    static normalizeWord(w) {
      return w.toLowerCase().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '');
    }

    static cleanText(text) {
      return String(text || '')
        .replace(/<[^>]+>/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
    }

    ingest(rawText) {
      const cleaned = RollingCaptionDeduper.cleanText(rawText);
      if (!cleaned) return null;

      const now = Date.now();
      if (now - this.lastUpdateMs > 6000) {
        this.lastRaw = '';
        this.lastTokens = [];
      }

      if (cleaned === this.lastRaw) {
        return null;
      }

      const rawWords = cleaned.split(' ').filter(Boolean);
      const normWords = rawWords.map(RollingCaptionDeduper.normalizeWord);

      // Ignore trivial shrink flicker when YouTube briefly drops trailing words.
      if (
        this.lastRaw &&
        cleaned.length < this.lastRaw.length &&
        this.lastRaw.toLowerCase().startsWith(cleaned.toLowerCase()) &&
        now - this.lastUpdateMs < 1800
      ) {
        return null;
      }

      // Compute suffix-prefix overlap between previous snapshot and current snapshot.
      let overlap = 0;
      const maxOverlap = Math.min(this.lastTokens.length, normWords.length);
      for (let len = maxOverlap; len >= 1; len -= 1) {
        let match = true;
        for (let i = 0; i < len; i += 1) {
          if (this.lastTokens[this.lastTokens.length - len + i] !== normWords[i]) {
            match = false;
            break;
          }
        }
        if (match) {
          overlap = len;
          break;
        }
      }

      const prevJoined = this.lastTokens.join(' ');
      const nextJoined = normWords.join(' ');

      this.lastRaw = cleaned;
      this.lastTokens = normWords;
      this.lastUpdateMs = now;

      // Exact same normalized words (punctuation tweak only) -> skip.
      if (prevJoined && nextJoined === prevJoined) {
        return null;
      }

      // If previous snapshot is a pure prefix, keep the growing utterance (bounded to 18 words).
      const displayWords = rawWords.length > 18 ? rawWords.slice(-18) : rawWords;
      const novelWords = overlap > 0 && overlap < rawWords.length ? rawWords.slice(overlap) : rawWords;

      if (overlap === rawWords.length && rawWords.length > 0) {
        return null;
      }

      return {
        text: displayWords.join(' '),
        novelText: novelWords.join(' '),
        overlap,
      };
    }
  }

  // ---------------------------------------------------------------------------
  // Extension State & Overlay UI
  // ---------------------------------------------------------------------------

  const state = {
    settings: { ...DEFAULT_SETTINGS },
    minimized: false,
    apiBackoffUntil: 0,
    requestId: 0,
    debounceTimer: null,
    highlightTimer: null,
    activeTokenIdx: 0,
    currentResult: null,
    lastSourceText: '',
    lastHref: location.href,
    studioOnline: null, // null | true | false
    studioCheckedUrl: '',
    attachedTracks: new WeakSet(),
    attachedVideos: new WeakSet(),
    observedPlayer: null,
    captionObserver: null,
    domObserver: null,
    inPlayer: false,
    customWidth: null,
    customHeight: null,
  };

  const deduper = new RollingCaptionDeduper();

  const ui = {
    root: null,
    header: null,
    dot: null,
    backendBadge: null,
    langBadge: null,
    sizeBtns: [],
    avatarBtn: null,
    minBtn: null,
    body: null,
    glossRow: null,
    nmmRow: null,
    sourceLine: null,
    noticeBox: null,
    noticeText: null,
    noticeBtn: null,
    avatarDrawer: null,
    avatarIframe: null,
    avatarOffline: null,
    avatarOfflineMsg: null,
    miniPill: null,
    miniDot: null,
    resizeHandle: null,
  };

  function el(tag, className, attrs = {}) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && typeof v !== 'undefined') {
        node.setAttribute(k, String(v));
      }
    }
    return node;
  }

  function safeRuntimeSendMessage(message) {
    return new Promise((resolve) => {
      try {
        if (!chrome?.runtime?.id || !chrome.runtime.sendMessage) {
          resolve({ ok: false, error: 'Extension context unavailable' });
          return;
        }
        chrome.runtime.sendMessage(message, (response) => {
          if (chrome.runtime.lastError) {
            resolve({ ok: false, error: chrome.runtime.lastError.message || 'Runtime error' });
            return;
          }
          resolve(response || { ok: false, error: 'Empty response' });
        });
      } catch {
        resolve({ ok: false, error: 'Extension context invalidated' });
      }
    });
  }

  function saveSettings(patch) {
    state.settings = { ...state.settings, ...patch };
    try {
      if (chrome?.runtime?.id && chrome.storage?.sync?.set) {
        chrome.storage.sync.set(patch).catch(() => {});
      }
    } catch {
      // Ignore invalidated context.
    }
  }

  function buildOverlay() {
    if (ui.root) return;

    const root = el('aside', 'islcb-root', {
      role: 'region',
      'aria-label': 'Indian Sign Language Caption Box',
      'data-size': state.settings.size || 'M',
      'data-minimized': 'false',
      'data-hidden': 'true',
    });

    // Minimized pill
    const miniPill = el('button', 'islcb-mini-pill', {
      type: 'button',
      'aria-label': 'Restore ISL Caption Box',
      hidden: '',
    });
    const miniDot = el('span', 'islcb-dot', { 'data-mode': 'fallback' });
    const miniText = document.createElement('span');
    miniText.textContent = 'ISL';
    miniPill.append(miniDot, miniText);
    miniPill.addEventListener('click', () => {
      state.minimized = false;
      syncUiChrome();
    });

    // Header (drag handle)
    const header = el('div', 'islcb-header');
    const titleGroup = el('div', 'islcb-title-group');
    const dot = el('span', 'islcb-dot', { 'data-mode': 'fallback' });
    const brand = el('span', 'islcb-brand');
    brand.textContent = 'ISL';
    const langBadge = el('span', 'islcb-badge', { 'data-tone': 'sky' });
    langBadge.textContent = 'EN';
    const backendBadge = el('span', 'islcb-badge', { 'data-tone': 'amber' });
    backendBadge.textContent = 'offline_ext';
    titleGroup.append(dot, brand, langBadge, backendBadge);

    const controls = el('div', 'islcb-controls');
    const sizeGroup = el('div', 'islcb-size-group', { role: 'group', 'aria-label': 'Overlay size' });
    const sizeBtns = ['S', 'M', 'L'].map((sz) => {
      const btn = el('button', 'islcb-btn', {
        type: 'button',
        'data-size': sz,
        'aria-pressed': sz === (state.settings.size || 'M') ? 'true' : 'false',
        title: `Size ${sz}`,
      });
      btn.textContent = sz;
      btn.addEventListener('click', () => {
        state.customWidth = null;
        state.customHeight = null;
        root.style.width = '';
        root.style.height = '';
        saveSettings({ size: sz });
        syncUiChrome();
        clampPosition();
      });
      sizeGroup.appendChild(btn);
      return btn;
    });

    const avatarBtn = el('button', 'islcb-btn', {
      type: 'button',
      'aria-pressed': String(Boolean(state.settings.showAvatarFrame)),
      title: 'Toggle 3D Signer iframe drawer',
    });
    avatarBtn.textContent = '3D';
    avatarBtn.addEventListener('click', () => {
      const next = !state.settings.showAvatarFrame;
      saveSettings({ showAvatarFrame: next });
      syncUiChrome();
      if (next) void ensureStudioChecked(true);
    });

    const minBtn = el('button', 'islcb-btn', {
      type: 'button',
      'aria-label': 'Minimize ISL Caption Box',
      title: 'Minimize',
    });
    minBtn.textContent = '−';
    minBtn.addEventListener('click', () => {
      state.minimized = true;
      syncUiChrome();
    });

    controls.append(sizeGroup, avatarBtn, minBtn);
    header.append(titleGroup, controls);

    // Body
    const body = el('div', 'islcb-body', { 'aria-live': 'polite' });
    const glossRow = el('div', 'islcb-gloss-row');
    const emptyMsg = el('span', 'islcb-empty');
    emptyMsg.textContent = 'Waiting for video captions… (turn on CC in player)';
    glossRow.appendChild(emptyMsg);

    const nmmRow = el('div', 'islcb-meta-row');
    const sourceLine = el('div', 'islcb-source-line');
    sourceLine.hidden = true;

    const noticeBox = el('div', 'islcb-notice');
    noticeBox.hidden = true;
    const noticeText = document.createElement('span');
    const noticeBtn = el('button', 'islcb-notice-btn', { type: 'button' });
    noticeBtn.textContent = 'Retry API';
    noticeBtn.addEventListener('click', () => {
      state.apiBackoffUntil = 0;
      if (state.lastSourceText) {
        void processCaptionText(state.lastSourceText, true);
      }
    });
    noticeBox.append(noticeText, noticeBtn);

    body.append(glossRow, nmmRow, sourceLine, noticeBox);

    // 3D Signer iframe drawer
    const avatarDrawer = el('div', 'islcb-avatar-drawer');
    avatarDrawer.hidden = true;
    const avatarIframe = el('iframe', 'islcb-avatar-frame', {
      title: 'ISL 3D Signer Studio',
      loading: 'lazy',
      referrerpolicy: 'no-referrer',
    });
    avatarIframe.hidden = true;

    const avatarOffline = el('div', 'islcb-avatar-offline');
    const offlineTitle = document.createElement('strong');
    offlineTitle.textContent = 'Local 3D Studio Offline';
    const offlineMsg = document.createElement('span');
    offlineMsg.textContent = 'Start the studio app to enable the live 3D signer drawer:';
    const offlineCmd = document.createElement('code');
    offlineCmd.textContent = 'cd apps/web && npm run dev';
    const offlineRetry = el('button', 'islcb-notice-btn', { type: 'button' });
    offlineRetry.textContent = 'Check Again';
    offlineRetry.addEventListener('click', () => {
      void ensureStudioChecked(true);
    });
    avatarOffline.append(offlineTitle, offlineMsg, offlineCmd, offlineRetry);
    avatarDrawer.append(avatarIframe, avatarOffline);

    // Resize handle
    const resizeHandle = el('div', 'islcb-resize-handle', {
      role: 'separator',
      'aria-label': 'Resize ISL Caption Box',
    });

    root.append(miniPill, header, body, avatarDrawer, resizeHandle);

    ui.root = root;
    ui.header = header;
    ui.dot = dot;
    ui.backendBadge = backendBadge;
    ui.langBadge = langBadge;
    ui.sizeBtns = sizeBtns;
    ui.avatarBtn = avatarBtn;
    ui.minBtn = minBtn;
    ui.body = body;
    ui.glossRow = glossRow;
    ui.nmmRow = nmmRow;
    ui.sourceLine = sourceLine;
    ui.noticeBox = noticeBox;
    ui.noticeText = noticeText;
    ui.noticeBtn = noticeBtn;
    ui.avatarDrawer = avatarDrawer;
    ui.avatarIframe = avatarIframe;
    ui.avatarOffline = avatarOffline;
    ui.avatarOfflineMsg = offlineMsg;
    ui.miniPill = miniPill;
    ui.miniDot = miniDot;
    ui.resizeHandle = resizeHandle;

    attachDragBehavior();
    attachResizeBehavior();
    mountOverlay();
    syncUiChrome();
  }

  function getYouTubePlayerContainer() {
    const fs = document.fullscreenElement;
    if (fs && fs.classList && fs.classList.contains('html5-video-player')) {
      return fs;
    }
    return document.querySelector('#movie_player.html5-video-player, .html5-video-player');
  }

  function shouldShowOverlay() {
    if (!state.settings.enabled) return false;
    const isYt = /(^|\.)youtube\.com$/i.test(location.hostname);
    if (isYt) {
      if (/(^\/watch|^\/live|^\/shorts|^\/embed)/i.test(location.pathname)) {
        return true;
      }
      return Boolean(document.querySelector('.html5-video-player video'));
    }
    return Boolean(document.querySelector('video'));
  }

  function mountOverlay() {
    if (!ui.root) return;
    const ytPlayer = getYouTubePlayerContainer();
    const target = ytPlayer || document.body;
    if (!target) return;

    state.inPlayer = Boolean(ytPlayer);
    ui.root.classList.toggle('islcb-in-player', state.inPlayer);

    if (ui.root.parentElement !== target) {
      target.appendChild(ui.root);
      applyPosition();
      clampPosition();
    }
  }

  function getContainerSize() {
    if (state.inPlayer && ui.root && ui.root.parentElement) {
      const rect = ui.root.parentElement.getBoundingClientRect();
      return { w: Math.max(300, rect.width), h: Math.max(200, rect.height) };
    }
    return { w: window.innerWidth, h: window.innerHeight };
  }

  function applyPosition() {
    if (!ui.root) return;
    const pos = state.settings.position;
    if (pos && Number.isFinite(pos.left) && Number.isFinite(pos.top)) {
      ui.root.style.right = 'auto';
      ui.root.style.bottom = 'auto';
      ui.root.style.left = `${Math.max(8, pos.left)}px`;
      ui.root.style.top = `${Math.max(8, pos.top)}px`;
    } else {
      ui.root.style.left = 'auto';
      ui.root.style.top = 'auto';
      ui.root.style.right = '16px';
      ui.root.style.bottom = state.inPlayer ? '68px' : '20px';
    }
  }

  function clampPosition() {
    if (!ui.root || ui.root.getAttribute('data-hidden') === 'true') return;
    const pos = state.settings.position;
    if (!pos || !Number.isFinite(pos.left) || !Number.isFinite(pos.top)) return;
    const container = getContainerSize();
    const rect = ui.root.getBoundingClientRect();
    const maxLeft = Math.max(8, container.w - rect.width - 8);
    const maxTop = Math.max(8, container.h - rect.height - 8);
    const nextLeft = Math.max(8, Math.min(maxLeft, pos.left));
    const nextTop = Math.max(8, Math.min(maxTop, pos.top));
    ui.root.style.left = `${Math.round(nextLeft)}px`;
    ui.root.style.top = `${Math.round(nextTop)}px`;
  }

  function attachDragBehavior() {
    let dragging = null;

    ui.header.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || e.target.closest('button')) return;
      e.preventDefault();
      const rect = ui.root.getBoundingClientRect();
      const parentRect = state.inPlayer && ui.root.parentElement
        ? ui.root.parentElement.getBoundingClientRect()
        : { left: 0, top: 0 };

      dragging = {
        pointerId: e.pointerId,
        offsetX: e.clientX - rect.left,
        offsetY: e.clientY - rect.top,
        parentLeft: parentRect.left,
        parentTop: parentRect.top,
        lastLeft: rect.left - parentRect.left,
        lastTop: rect.top - parentRect.top,
      };
      ui.root.classList.add('islcb-dragging');
      ui.header.setPointerCapture(e.pointerId);
    });

    ui.header.addEventListener('pointermove', (e) => {
      if (!dragging || e.pointerId !== dragging.pointerId) return;
      const container = getContainerSize();
      const rect = ui.root.getBoundingClientRect();
      const rawLeft = e.clientX - dragging.offsetX - dragging.parentLeft;
      const rawTop = e.clientY - dragging.offsetY - dragging.parentTop;
      const left = Math.max(8, Math.min(Math.max(8, container.w - rect.width - 8), rawLeft));
      const top = Math.max(8, Math.min(Math.max(8, container.h - rect.height - 8), rawTop));
      dragging.lastLeft = Math.round(left);
      dragging.lastTop = Math.round(top);
      ui.root.style.right = 'auto';
      ui.root.style.bottom = 'auto';
      ui.root.style.left = `${dragging.lastLeft}px`;
      ui.root.style.top = `${dragging.lastTop}px`;
    });

    const endDrag = (e) => {
      if (!dragging || e.pointerId !== dragging.pointerId) return;
      ui.root.classList.remove('islcb-dragging');
      saveSettings({ position: { left: dragging.lastLeft, top: dragging.lastTop } });
      dragging = null;
    };
    ui.header.addEventListener('pointerup', endDrag);
    ui.header.addEventListener('pointercancel', endDrag);
  }

  function attachResizeBehavior() {
    let resizing = null;

    ui.resizeHandle.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      const rect = ui.root.getBoundingClientRect();
      const parentRect = state.inPlayer && ui.root.parentElement
        ? ui.root.parentElement.getBoundingClientRect()
        : { left: 0, top: 0 };

      resizing = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        startW: rect.width,
        startH: rect.height,
        left: rect.left - parentRect.left,
        top: rect.top - parentRect.top,
      };
      ui.root.style.right = 'auto';
      ui.root.style.bottom = 'auto';
      ui.root.style.left = `${Math.round(resizing.left)}px`;
      ui.root.style.top = `${Math.round(resizing.top)}px`;
      ui.root.classList.add('islcb-resizing');
      ui.resizeHandle.setPointerCapture(e.pointerId);
    });

    ui.resizeHandle.addEventListener('pointermove', (e) => {
      if (!resizing || e.pointerId !== resizing.pointerId) return;
      const container = getContainerSize();
      const maxW = Math.min(760, Math.max(260, container.w - resizing.left - 8));
      const maxH = Math.min(620, Math.max(112, container.h - resizing.top - 8));
      const nextW = Math.round(Math.max(248, Math.min(maxW, resizing.startW + (e.clientX - resizing.startX))));
      const nextH = Math.round(Math.max(112, Math.min(maxH, resizing.startH + (e.clientY - resizing.startY))));
      state.customWidth = nextW;
      state.customHeight = nextH;
      ui.root.style.width = `${nextW}px`;
      ui.root.style.height = `${nextH}px`;
    });

    const endResize = (e) => {
      if (!resizing || e.pointerId !== resizing.pointerId) return;
      ui.root.classList.remove('islcb-resizing');
      resizing = null;
    };
    ui.resizeHandle.addEventListener('pointerup', endResize);
    ui.resizeHandle.addEventListener('pointercancel', endResize);
  }

  function syncUiChrome() {
    if (!ui.root) return;
    const visible = shouldShowOverlay();
    ui.root.setAttribute('data-hidden', visible ? 'false' : 'true');
    ui.root.setAttribute('data-size', state.settings.size || 'M');
    ui.root.setAttribute('data-minimized', state.minimized ? 'true' : 'false');

    ui.miniPill.hidden = !state.minimized;
    ui.header.hidden = state.minimized;
    ui.body.hidden = state.minimized;
    ui.resizeHandle.hidden = state.minimized;

    for (const btn of ui.sizeBtns) {
      btn.setAttribute('aria-pressed', btn.dataset.size === (state.settings.size || 'M') ? 'true' : 'false');
    }

    const showAvatar = Boolean(state.settings.showAvatarFrame) && !state.minimized;
    ui.avatarBtn.setAttribute('aria-pressed', String(Boolean(state.settings.showAvatarFrame)));
    ui.avatarDrawer.hidden = !showAvatar;
    if (showAvatar) {
      void ensureStudioChecked(false);
    }

    ui.nmmRow.hidden = !state.settings.showNmm || ui.nmmRow.childElementCount === 0;
    applyPosition();
    clampPosition();
  }

  async function ensureStudioChecked(force) {
    const url = String(state.settings.studioUrl || DEFAULT_SETTINGS.studioUrl).trim();
    if (!force && state.studioCheckedUrl === url && state.studioOnline !== null) {
      updateStudioDrawer();
      return;
    }
    state.studioCheckedUrl = url;
    const res = await safeRuntimeSendMessage({ action: 'ISL_STUDIO_HEALTH', studioUrl: url });
    state.studioOnline = Boolean(res && res.ok);
    updateStudioDrawer(res && res.error);
  }

  function updateStudioDrawer(errMsg) {
    if (!ui.avatarDrawer) return;
    const url = String(state.settings.studioUrl || DEFAULT_SETTINGS.studioUrl).trim();
    if (state.studioOnline) {
      ui.avatarOffline.hidden = true;
      ui.avatarIframe.hidden = false;
      if (ui.avatarIframe.src !== url) {
        ui.avatarIframe.src = url;
      }
      if (state.currentResult) {
        postCaptionToStudio(state.currentResult);
      }
    } else {
      ui.avatarIframe.hidden = true;
      ui.avatarOffline.hidden = false;
      ui.avatarOfflineMsg.textContent = errMsg
        ? `${errMsg} (${url}). Start the local studio:`
        : `Start the local 3D studio (${url}):`;
    }
  }

  function postCaptionToStudio(result) {
    if (!state.settings.showAvatarFrame || !state.studioOnline || !ui.avatarIframe?.contentWindow) {
      return;
    }
    try {
      const targetOrigin = new URL(state.settings.studioUrl || DEFAULT_SETTINGS.studioUrl).origin;
      ui.avatarIframe.contentWindow.postMessage(
        {
          type: 'ISL_CAPTION_UPDATE',
          source: 'isl-caption-box-extension',
          version: '1.0.0',
          payload: {
            text: state.lastSourceText,
            englishText: result.englishText,
            sourceLanguage: result.sourceLanguage,
            translationBackend: result.translationBackend,
            glossTokens: result.glossTokens,
            nmmMarkers: result.nmmMarkers,
            timestamp: Date.now(),
          },
        },
        targetOrigin,
      );
    } catch {
      // Ignore invalid studio URL or detached frame.
    }
  }

  function stopHighlightTimer() {
    if (state.highlightTimer) {
      clearInterval(state.highlightTimer);
      state.highlightTimer = null;
    }
  }

  function renderResult(result, sourceText, noticeOverride) {
    if (!ui.root) return;
    state.currentResult = result;
    state.activeTokenIdx = 0;
    stopHighlightTimer();

    const backend = result.translationBackend || 'offline_ext';
    const isLiveApi = backend === 'indictrans2' || backend === 'identity_en';
    const dotMode = isLiveApi ? 'api' : 'fallback';
    ui.dot.setAttribute('data-mode', dotMode);
    ui.miniDot.setAttribute('data-mode', dotMode);

    ui.backendBadge.textContent = backend;
    ui.backendBadge.setAttribute('data-tone', backend === 'indictrans2' ? 'teal' : backend === 'identity_en' ? 'sky' : 'amber');
    ui.langBadge.textContent = String(result.sourceLanguageLabel || result.sourceLanguage || 'EN');

    // Gloss pills
    const tokens = Array.isArray(result.glossTokens) ? result.glossTokens : [];
    const pillNodes = [];
    if (tokens.length === 0) {
      const empty = el('span', 'islcb-empty');
      empty.textContent = 'No sign tokens detected.';
      ui.glossRow.replaceChildren(empty);
    } else {
      tokens.forEach((tok, idx) => {
        const pill = el('span', 'islcb-pill', {
          'data-token-type': tok.token_type || 'sign',
          'data-active': idx === 0 ? 'true' : 'false',
          title: tok.source_word ? `Source: ${tok.source_word} (${tok.pose_source || 'baseline'})` : tok.token_type || 'sign',
        });
        pill.textContent = String(tok.gloss || '').trim();
        pillNodes.push(pill);
      });
      ui.glossRow.replaceChildren(...pillNodes);

      if (pillNodes.length > 1) {
        state.highlightTimer = setInterval(() => {
          state.activeTokenIdx = (state.activeTokenIdx + 1) % pillNodes.length;
          pillNodes.forEach((p, i) => {
            p.setAttribute('data-active', i === state.activeTokenIdx ? 'true' : 'false');
          });
        }, 520);
      }
    }

    // NMM badges
    const nmmList = Array.isArray(result.nmmMarkers) ? result.nmmMarkers.filter((m) => m && m !== 'neutral') : [];
    if (state.settings.showNmm && nmmList.length > 0) {
      const badges = nmmList.map((tag) => {
        const badge = el('span', 'islcb-nmm', { 'data-nmm': tag });
        badge.textContent = NMM_LABELS[tag] || tag;
        return badge;
      });
      ui.nmmRow.replaceChildren(...badges);
      ui.nmmRow.hidden = false;
    } else {
      ui.nmmRow.replaceChildren();
      ui.nmmRow.hidden = true;
    }

    // Source line
    if (sourceText) {
      ui.sourceLine.textContent =
        result.englishText && result.englishText !== sourceText
          ? `${sourceText} → ${result.englishText}`
          : sourceText;
      ui.sourceLine.hidden = false;
    } else {
      ui.sourceLine.hidden = true;
    }

    // Honest fallback / warning notice (amber)
    const noticeMsg = noticeOverride || (Array.isArray(result.warnings) && result.warnings[0]) || '';
    if (noticeMsg) {
      ui.noticeText.textContent = noticeMsg;
      ui.noticeBtn.hidden = !state.settings.useApi;
      ui.noticeBox.hidden = false;
    } else {
      ui.noticeBox.hidden = true;
    }

    postCaptionToStudio(result);
  }

  async function processCaptionText(text, forceApi = false) {
    const cleaned = String(text || '').trim();
    if (!cleaned) return;

    state.lastSourceText = cleaned;
    const detected = detectLanguageOffline(cleaned);
    const offlineResult = glossOffline(cleaned, detected);
    const myRequestId = (state.requestId += 1);

    const apiEnabled = Boolean(state.settings.useApi);
    const inBackoff = !forceApi && Date.now() < state.apiBackoffUntil;

    if (!apiEnabled) {
      renderResult(offlineResult, cleaned, '');
      return;
    }

    if (inBackoff) {
      renderResult(
        offlineResult,
        cleaned,
        offlineResult.warnings[0] || 'Pipeline API offline — using built-in offline engine.',
      );
      return;
    }

    // Show immediate offline preview while waiting (up to 2s) for the live Pipeline API.
    renderResult(offlineResult, cleaned, offlineResult.warnings[0] || '');

    const res = await safeRuntimeSendMessage({
      action: 'ISL_TRANSLATE',
      text: cleaned,
      sourceLang: detected.code,
      apiBase: state.settings.apiBase,
    });

    if (myRequestId !== state.requestId) {
      return;
    }

    if (res && res.ok && res.result) {
      state.apiBackoffUntil = 0;
      const notice =
        res.result.translationBackend === 'heuristic_fallback'
          ? 'API heuristic fallback (install .[indic] for neural IndicTrans2).'
          : '';
      renderResult(res.result, cleaned, notice);
    } else {
      state.apiBackoffUntil = Date.now() + 8000;
      const errLabel = (res && res.error) || 'API unreachable';
      const fallbackMsg = detected.isIndic
        ? `${errLabel} — detected ${detected.label}; start local API for full translation.`
        : `${errLabel} — using built-in offline ISL engine.`;
      renderResult(offlineResult, cleaned, fallbackMsg);
    }
  }

  function queueCaptionSnapshot(rawText) {
    if (!state.settings.enabled) return;
    const update = deduper.ingest(rawText);
    if (!update) return;

    if (state.debounceTimer) {
      clearTimeout(state.debounceTimer);
    }
    state.debounceTimer = setTimeout(() => {
      void processCaptionText(update.text);
    }, 140);
  }

  // ---------------------------------------------------------------------------
  // Caption Capture: YouTube (.ytp-caption-segment) + Generic HTML5 <track>
  // ---------------------------------------------------------------------------

  function readYouTubeCaptionSnapshot() {
    const segments = document.querySelectorAll('.ytp-caption-window-container .ytp-caption-segment');
    if (!segments || segments.length === 0) return '';
    const parts = [];
    for (const seg of segments) {
      const t = (seg.textContent || '').replace(/\s+/g, ' ').trim();
      if (t) parts.push(t);
    }
    return parts.join(' ').trim();
  }

  function attachYouTubeCaptionObserver() {
    const container =
      document.querySelector('.ytp-caption-window-container') ||
      getYouTubePlayerContainer() ||
      document.body;
    if (!container || container === state.observedPlayer) return;

    if (state.captionObserver) {
      state.captionObserver.disconnect();
    }
    state.observedPlayer = container;
    state.captionObserver = new MutationObserver(() => {
      if (!state.settings.enabled) return;
      const snap = readYouTubeCaptionSnapshot();
      if (snap) {
        queueCaptionSnapshot(snap);
      }
    });
    state.captionObserver.observe(container, {
      childList: true,
      subtree: true,
      characterData: true,
    });
  }

  function bindTrack(track) {
    if (!track || state.attachedTracks.has(track)) return;
    state.attachedTracks.add(track);
    track.addEventListener('cuechange', () => {
      if (!state.settings.enabled || !track.activeCues || track.activeCues.length === 0) return;
      const lines = [];
      for (let i = 0; i < track.activeCues.length; i += 1) {
        const cue = track.activeCues[i];
        if (cue && typeof cue.text === 'string') {
          lines.push(cue.text);
        }
      }
      const joined = lines.join(' ').trim();
      if (joined) queueCaptionSnapshot(joined);
    });
  }

  function bindVideoElement(video) {
    if (!video || state.attachedVideos.has(video)) return;
    state.attachedVideos.add(video);

    video.addEventListener('seeked', () => {
      deduper.reset();
    });

    const tracks = video.textTracks;
    if (tracks) {
      for (let i = 0; i < tracks.length; i += 1) {
        bindTrack(tracks[i]);
      }
      tracks.addEventListener('addtrack', (event) => {
        if (event && event.track) bindTrack(event.track);
      });
    }
  }

  function scanVideos() {
    const videos = document.querySelectorAll('video');
    for (const v of videos) {
      bindVideoElement(v);
    }
  }

  function handleNavigationChange() {
    if (location.href !== state.lastHref) {
      state.lastHref = location.href;
      deduper.reset();
      state.lastSourceText = '';
      state.requestId += 1;
      stopHighlightTimer();
      state.observedPlayer = null;
      if (ui.glossRow) {
        const empty = el('span', 'islcb-empty');
        empty.textContent = 'Waiting for video captions… (turn on CC in player)';
        ui.glossRow.replaceChildren(empty);
      }
      if (ui.nmmRow) {
        ui.nmmRow.replaceChildren();
        ui.nmmRow.hidden = true;
      }
      if (ui.sourceLine) ui.sourceLine.hidden = true;
      if (ui.noticeBox) ui.noticeBox.hidden = true;
    }
    mountOverlay();
    syncUiChrome();
    attachYouTubeCaptionObserver();
    scanVideos();
  }

  function attachGlobalObservers() {
    // YouTube SPA events
    window.addEventListener('yt-navigate-finish', handleNavigationChange);
    window.addEventListener('yt-page-data-updated', handleNavigationChange);
    window.addEventListener('popstate', handleNavigationChange);
    document.addEventListener('fullscreenchange', () => {
      mountOverlay();
      syncUiChrome();
    });
    window.addEventListener('resize', clampPosition);

    // Lightweight URL poll for SPA transitions that skip events
    setInterval(() => {
      if (location.href !== state.lastHref) {
        handleNavigationChange();
      } else {
        attachYouTubeCaptionObserver();
      }
    }, 1000);

    // Watch for dynamically mounted <video> elements or player containers
    state.domObserver = new MutationObserver(() => {
      if (!ui.root) buildOverlay();
      if (!state.inPlayer && getYouTubePlayerContainer()) {
        mountOverlay();
        syncUiChrome();
      }
      scanVideos();
      if (!state.observedPlayer || state.observedPlayer === document.body) {
        attachYouTubeCaptionObserver();
      }
    });
    if (document.body) {
      state.domObserver.observe(document.body, { childList: true, subtree: true });
    }
  }

  function watchStorageChanges() {
    try {
      if (!chrome?.storage?.onChanged) return;
      chrome.storage.onChanged.addListener((changes, areaName) => {
        if (areaName !== 'sync') return;
        let resetBackoff = false;
        let recheckStudio = false;
        for (const [key, { newValue }] of Object.entries(changes)) {
          if (Object.prototype.hasOwnProperty.call(DEFAULT_SETTINGS, key)) {
            state.settings[key] = typeof newValue === 'undefined' ? DEFAULT_SETTINGS[key] : newValue;
            if (key === 'useApi' || key === 'apiBase') resetBackoff = true;
            if (key === 'studioUrl') recheckStudio = true;
            if (key === 'size') {
              state.customWidth = null;
              state.customHeight = null;
              if (ui.root) {
                ui.root.style.width = '';
                ui.root.style.height = '';
              }
            }
          }
        }
        if (resetBackoff) {
          state.apiBackoffUntil = 0;
          if (state.lastSourceText) void processCaptionText(state.lastSourceText, true);
        }
        if (recheckStudio) {
          state.studioOnline = null;
          state.studioCheckedUrl = '';
          if (state.settings.showAvatarFrame) void ensureStudioChecked(true);
        }
        syncUiChrome();
      });
    } catch {
      // Ignore context errors.
    }
  }

  async function init() {
    try {
      if (chrome?.storage?.sync?.get) {
        const stored = await chrome.storage.sync.get(Object.keys(DEFAULT_SETTINGS));
        state.settings = { ...DEFAULT_SETTINGS, ...stored };
      }
    } catch {
      state.settings = { ...DEFAULT_SETTINGS };
    }

    buildOverlay();
    attachGlobalObservers();
    watchStorageChanges();
    attachYouTubeCaptionObserver();
    scanVideos();
    syncUiChrome();
  }

  void init();
})();

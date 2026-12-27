import { generatePoseFramesForCues } from './subtitles.ts';
import type { CaptionPlan, Cue, GlossToken, NMMTag, TokenType } from './types.ts';

interface DemoTokenSpec {
  gloss: string;
  type: TokenType;
  src: string;
  nmm: NMMTag;
}

interface DemoCueSpec {
  start: number;
  end: number;
  source: string;
  english: string;
  nmm: NMMTag[];
  tokens: DemoTokenSpec[];
}

function makePlan(params: {
  languageCode: string;
  languageLabel: string;
  cues: DemoCueSpec[];
  note: string;
}): CaptionPlan {
  const fps = 30;
  const cues: Cue[] = params.cues.map((spec, idx) => {
    const dur = spec.end - spec.start;
    const step = dur / spec.tokens.length;
    const glossTokens: GlossToken[] = spec.tokens.map((tk, ti) => ({
      gloss: tk.gloss,
      token_type: tk.type,
      source_word: tk.src,
      start_sec: Math.round((spec.start + ti * step) * 1000) / 1000,
      end_sec: Math.round((ti === spec.tokens.length - 1 ? spec.end : spec.start + (ti + 1) * step) * 1000) / 1000,
      pose_source: tk.type === 'fingerspell' ? 'fingerspell_placeholder' : 'procedural_baseline',
      nmm: tk.nmm,
    }));

    return {
      id: `cue_${idx + 1}`,
      index: idx + 1,
      start_sec: spec.start,
      end_sec: spec.end,
      source_text: spec.source,
      english_text: spec.english,
      gloss_tokens: glossTokens,
      nmm_markers: spec.nmm,
    };
  });

  const durationSec = Math.round(((cues[cues.length - 1]?.end_sec ?? 4) + 0.5) * 1000) / 1000;
  return {
    version: '1.0.0',
    source_language: params.languageCode,
    source_language_label: params.languageLabel,
    translation_backend: 'passthrough_demo',
    fps,
    duration_sec: durationSec,
    cues,
    frames: generatePoseFramesForCues(cues, durationSec, fps),
    warnings: [
      params.note,
      'Baseline Preview: built-in demo plans use procedural baseline keyframes. Import CC BY 4.0 .pose clips (INCLUDE / studio capture) for verified Deaf-signer motion.',
    ],
  };
}

export interface SamplePlanEntry {
  id: string;
  chipLabel: string;
  nativeName: string;
  plan: CaptionPlan;
}

export const SAMPLE_PLANS: SamplePlanEntry[] = [
  {
    id: 'en',
    chipLabel: 'English',
    nativeName: 'English',
    plan: makePlan({
      languageCode: 'eng_Latn',
      languageLabel: 'English',
      note: 'Built-in English demo showcasing ISL [TIME] + [TOPIC] + SOV + [WH/NEG] reordering and NMMs.',
      cues: [
        {
          start: 0.2,
          end: 2.8,
          source: 'Hello! Welcome to accessible video captions.',
          english: 'Hello! Welcome to accessible video captions.',
          nmm: ['topic'],
          tokens: [
            { gloss: 'HELLO', type: 'sign', src: 'Hello', nmm: 'neutral' },
            { gloss: 'VIDEO', type: 'topic', src: 'video', nmm: 'topic' },
            { gloss: 'CAPTION', type: 'sign', src: 'captions', nmm: 'neutral' },
            { gloss: 'WELCOME', type: 'sign', src: 'Welcome', nmm: 'neutral' },
          ],
        },
        {
          start: 3.1,
          end: 5.9,
          source: 'Tomorrow, where does the morning train leave?',
          english: 'Tomorrow, where does the morning train leave?',
          nmm: ['wh_question'],
          tokens: [
            { gloss: 'TOMORROW', type: 'time', src: 'Tomorrow', nmm: 'neutral' },
            { gloss: 'TRAIN', type: 'topic', src: 'train', nmm: 'topic' },
            { gloss: 'START', type: 'sign', src: 'leave', nmm: 'wh_question' },
            { gloss: 'WHERE', type: 'wh', src: 'where', nmm: 'wh_question' },
          ],
        },
        {
          start: 6.2,
          end: 8.8,
          source: 'Do you need help right now?',
          english: 'Do you need help right now?',
          nmm: ['yn_question'],
          tokens: [
            { gloss: 'NOW', type: 'time', src: 'now', nmm: 'neutral' },
            { gloss: 'YOU', type: 'sign', src: 'you', nmm: 'yn_question' },
            { gloss: 'HELP', type: 'sign', src: 'help', nmm: 'yn_question' },
            { gloss: 'NEED', type: 'sign', src: 'need', nmm: 'yn_question' },
          ],
        },
        {
          start: 9.1,
          end: 11.7,
          source: 'Please do not wait outside the station.',
          english: 'Please do not wait outside the station.',
          nmm: ['negation'],
          tokens: [
            { gloss: 'PLEASE', type: 'sign', src: 'Please', nmm: 'neutral' },
            { gloss: 'STATION', type: 'sign', src: 'station', nmm: 'neutral' },
            { gloss: 'WAIT', type: 'sign', src: 'wait', nmm: 'negation' },
            { gloss: 'NOT', type: 'neg', src: 'not', nmm: 'negation' },
          ],
        },
      ],
    }),
  },
  {
    id: 'hi',
    chipLabel: 'Hindi',
    nativeName: 'हिन्दी',
    plan: makePlan({
      languageCode: 'hin_Deva',
      languageLabel: 'Hindi (हिन्दी)',
      note: 'Built-in Hindi demo (हिन्दी). Live backend uses AI4Bharat IndicTrans2 for all 22 scheduled Indic languages.',
      cues: [
        {
          start: 0.2,
          end: 2.9,
          source: 'नमस्ते! आपका यहाँ स्वागत है।',
          english: 'Hello! You are welcome here.',
          nmm: ['neutral'],
          tokens: [
            { gloss: 'HELLO', type: 'sign', src: 'नमस्ते', nmm: 'neutral' },
            { gloss: 'YOU', type: 'sign', src: 'आपका', nmm: 'neutral' },
            { gloss: 'WELCOME', type: 'sign', src: 'स्वागत', nmm: 'neutral' },
          ],
        },
        {
          start: 3.2,
          end: 6.1,
          source: 'कल मुझे अस्पताल कहाँ मिलेगा?',
          english: 'Tomorrow, where will I find the hospital?',
          nmm: ['wh_question'],
          tokens: [
            { gloss: 'TOMORROW', type: 'time', src: 'कल', nmm: 'neutral' },
            { gloss: 'HOSPITAL', type: 'topic', src: 'अस्पताल', nmm: 'topic' },
            { gloss: 'I', type: 'sign', src: 'मुझे', nmm: 'wh_question' },
            { gloss: 'WHERE', type: 'wh', src: 'कहाँ', nmm: 'wh_question' },
          ],
        },
        {
          start: 6.4,
          end: 9.0,
          source: 'क्या आज ट्रेन समय पर आएगी?',
          english: 'Will the train arrive on time today?',
          nmm: ['yn_question'],
          tokens: [
            { gloss: 'TODAY', type: 'time', src: 'आज', nmm: 'neutral' },
            { gloss: 'TRAIN', type: 'sign', src: 'ट्रेन', nmm: 'yn_question' },
            { gloss: 'TIME', type: 'sign', src: 'समय', nmm: 'yn_question' },
            { gloss: 'COME', type: 'sign', src: 'आएगी', nmm: 'yn_question' },
          ],
        },
        {
          start: 9.3,
          end: 11.8,
          source: 'आज स्कूल नहीं जाना है, धन्यवाद।',
          english: 'Not going to school today, thank you.',
          nmm: ['negation'],
          tokens: [
            { gloss: 'TODAY', type: 'time', src: 'आज', nmm: 'neutral' },
            { gloss: 'SCHOOL', type: 'sign', src: 'स्कूल', nmm: 'negation' },
            { gloss: 'GO', type: 'sign', src: 'जाना', nmm: 'negation' },
            { gloss: 'NOT', type: 'neg', src: 'नहीं', nmm: 'negation' },
            { gloss: 'THANK-YOU', type: 'sign', src: 'धन्यवाद', nmm: 'neutral' },
          ],
        },
      ],
    }),
  },
  {
    id: 'ta',
    chipLabel: 'Tamil',
    nativeName: 'தமிழ்',
    plan: makePlan({
      languageCode: 'tam_Taml',
      languageLabel: 'Tamil (தமிழ்)',
      note: 'Built-in Tamil demo (தமிழ்). Enable live Pipeline API for IndicTrans2 neural translation.',
      cues: [
        {
          start: 0.2,
          end: 2.9,
          source: 'வணக்கம்! தயவுசெய்து உள்ளே வாருங்கள்.',
          english: 'Hello! Please come inside.',
          nmm: ['neutral'],
          tokens: [
            { gloss: 'HELLO', type: 'sign', src: 'வணக்கம்', nmm: 'neutral' },
            { gloss: 'PLEASE', type: 'sign', src: 'தயவுசெய்து', nmm: 'neutral' },
            { gloss: 'COME', type: 'sign', src: 'வாருங்கள்', nmm: 'neutral' },
          ],
        },
        {
          start: 3.2,
          end: 6.0,
          source: 'இன்று மருத்துவமனை எங்கே உள்ளது?',
          english: 'Where is the hospital today?',
          nmm: ['wh_question'],
          tokens: [
            { gloss: 'TODAY', type: 'time', src: 'இன்று', nmm: 'neutral' },
            { gloss: 'HOSPITAL', type: 'topic', src: 'மருத்துவமனை', nmm: 'topic' },
            { gloss: 'WHERE', type: 'wh', src: 'எங்கே', nmm: 'wh_question' },
          ],
        },
        {
          start: 6.3,
          end: 9.0,
          source: 'உங்களுக்கு தண்ணீர் வேண்டுமா?',
          english: 'Do you want water?',
          nmm: ['yn_question'],
          tokens: [
            { gloss: 'YOU', type: 'sign', src: 'உங்களுக்கு', nmm: 'yn_question' },
            { gloss: 'WATER', type: 'sign', src: 'தண்ணீர்', nmm: 'yn_question' },
            { gloss: 'NEED', type: 'sign', src: 'வேண்டுமா', nmm: 'yn_question' },
          ],
        },
        {
          start: 9.3,
          end: 11.7,
          source: 'ரயில் தாமதம் இல்லை, நன்றி.',
          english: 'The train is not delayed, thank you.',
          nmm: ['negation'],
          tokens: [
            { gloss: 'TRAIN', type: 'sign', src: 'ரயில்', nmm: 'neutral' },
            { gloss: 'WAIT', type: 'sign', src: 'தாமதம்', nmm: 'negation' },
            { gloss: 'NOT', type: 'neg', src: 'இல்லை', nmm: 'negation' },
            { gloss: 'THANK-YOU', type: 'sign', src: 'நன்றி', nmm: 'neutral' },
          ],
        },
      ],
    }),
  },
  {
    id: 'bn',
    chipLabel: 'Bengali',
    nativeName: 'বাংলা',
    plan: makePlan({
      languageCode: 'ben_Beng',
      languageLabel: 'Bengali (বাংলা)',
      note: 'Built-in Bengali demo (বাংলা). Enable live Pipeline API for IndicTrans2 neural translation.',
      cues: [
        {
          start: 0.2,
          end: 2.9,
          source: 'নমস্কার! আপনার সাহায্য দরকার কি?',
          english: 'Hello! Do you need help?',
          nmm: ['yn_question'],
          tokens: [
            { gloss: 'HELLO', type: 'sign', src: 'নমস্কার', nmm: 'neutral' },
            { gloss: 'YOU', type: 'sign', src: 'আপনার', nmm: 'yn_question' },
            { gloss: 'HELP', type: 'sign', src: 'সাহায্য', nmm: 'yn_question' },
            { gloss: 'NEED', type: 'sign', src: 'দরকার', nmm: 'yn_question' },
          ],
        },
        {
          start: 3.2,
          end: 6.0,
          source: 'আগামীকাল স্কুল কখন শুরু হবে?',
          english: 'When will school start tomorrow?',
          nmm: ['wh_question'],
          tokens: [
            { gloss: 'TOMORROW', type: 'time', src: 'আগামীকাল', nmm: 'neutral' },
            { gloss: 'SCHOOL', type: 'topic', src: 'স্কুল', nmm: 'topic' },
            { gloss: 'START', type: 'sign', src: 'শুরু', nmm: 'wh_question' },
            { gloss: 'WHEN', type: 'wh', src: 'কখন', nmm: 'wh_question' },
          ],
        },
        {
          start: 6.3,
          end: 8.9,
          source: 'আমি এখন বাড়ি যাচ্ছি না।',
          english: 'I am not going home right now.',
          nmm: ['negation'],
          tokens: [
            { gloss: 'NOW', type: 'time', src: 'এখন', nmm: 'neutral' },
            { gloss: 'I', type: 'sign', src: 'আমি', nmm: 'negation' },
            { gloss: 'HOME', type: 'sign', src: 'বাড়ি', nmm: 'negation' },
            { gloss: 'GO', type: 'sign', src: 'যাচ্ছি', nmm: 'negation' },
            { gloss: 'NOT', type: 'neg', src: 'না', nmm: 'negation' },
          ],
        },
        {
          start: 9.2,
          end: 11.6,
          source: 'দয়া করে অপেক্ষা করুন, ধন্যবাদ।',
          english: 'Please wait, thank you.',
          nmm: ['neutral'],
          tokens: [
            { gloss: 'PLEASE', type: 'sign', src: 'দয়া', nmm: 'neutral' },
            { gloss: 'WAIT', type: 'sign', src: 'অপেক্ষা', nmm: 'neutral' },
            { gloss: 'THANK-YOU', type: 'sign', src: 'ধন্যবাদ', nmm: 'neutral' },
          ],
        },
      ],
    }),
  },
];

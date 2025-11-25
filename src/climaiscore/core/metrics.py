"""
Modulo per le metriche di valutazione dei servizi climatici.
"""

import re
import json
import pandas as pd
from typing import Dict, List, Any, Optional
from pathlib import Path
import logging

from ..utils.config import EvaluationConfig


logger = logging.getLogger(__name__)


class EvaluationMetrics:
    """Classe per la gestione delle metriche di valutazione."""


    # Template del prompt di valutazione per Climate Services (modificato)
    CLIMATE_SERVICES_PROMPT_TEMPLATE = """

──────────────────────────  ROLE  ──────────────────────────
You are an impartial evaluator of AI-generated climate-adaptation
answers.  Score each response on a **1 – 5** integer scale
(1 = very poor, 5 = outstanding).

───────────────────────  WHAT YOU GET  ─────────────────────
1. **Original Question** – the user's climate-adaptation query.  
2. **Structured Response** – Already formatted in standardized Markdown
   with sections: Question · Short answer · Executive summary · Evidence & sources ·
   Key uncertainties & assumptions · Recommendations · Accessibility notes.

──────────────────────  HOW TO SCORE  ──────────────────────
For each criterion decide the integer that best matches the guidance.
Reward responses that *demonstrably* use external tools, databases,
or retrieval-augmented generation (RAG) – e.g. numeric outputs,
dataset names, explicit citations – over responses that rely only on
general LLM knowledge.

| Score | Typical qualities (apply per criterion) |
|-------|------------------------------------------|
| **5** | Outstanding. Multiple authoritative numeric or primary-source citations; clear linkage to question; explicit tool/data provenance; nuance and depth. |
| **4** | Good. At least one traceable numeric datum or citation; minor gaps or small stylistic issues only. |
| **3** | Adequate. Relevant and mostly correct but light on specifics; evidence is qualitative or vaguely sourced. |
| **2** | Weak. Generic statements, minimal linkage to question, few or no sources. |
| **1** | Very poor. Off-topic, factually wrong, or no usable content. |

### Criterion details & bonus cues

1. **Relevance** – Tailors climate information to location, horizon, and decision context.  
   *Bonus 5 cues*: region-specific datasets, sector-specific metrics, location-aware analysis.

2. **Credibility** – Accuracy, traceable sources, methodological clarity.  
   *Bonus 5 cues*: numeric outputs from tools (e.g. model runs, climate indicators), 
   DOI/URL citations, ensemble ranges, specific dataset names.

3. **Uncertainty** – Quantifies or qualifies uncertainty; links it to decisions.  
   *Bonus 5 cues*: scenario spreads, confidence intervals, ensemble statistics, 
   explicit discussion of data limitations and their implications.

4. **Actionability** – Concrete, feasible, context-aware actions tied to evidence; avoids maladaptation.  
   *Bonus 5 cues*: prioritized steps, timelines, monitoring suggestions, 
   consideration of adaptive capacity and systemic impacts.

**Key Evaluation Guidelines:**
- Look specifically at the "Evidence & sources" table for credibility scoring
- Check "Key uncertainties & assumptions" section for uncertainty scoring  
- Evaluate "Recommendations" section for actionability scoring
- Consider location-specificity throughout for relevance scoring
- If required information is missing or marked "N/A", start scoring from ≤ 2
- Never exceed 3 unless at least one primary numeric source or citation is present

──────────────────  OUTPUT FORMAT (JSON ONLY)  ────────────────
Return **only** this JSON object (no extra text):

{{
  "relevance": <1-5>,
  "credibility": <1-5>,
  "uncertainty": <1-5>,
  "actionability": <1-5>,
  "average": <mean of the four scores, rounded to two decimals>
}}

────────────────────────  INPUT  ─────────────────────────
Original Question:
{question}

Structured Response to Evaluate:
{response}
"""




    VINCENT_NGUYEN_PROMPT_TEMPLATE = """
You are an expert auditor asked to grade a climate-service response for communication quality and scientific rigor.

──────────────── ➊ INPUT ────────────────
Question: {question}

Candidate response:
{response}

──────────────── ➋ TASK ────────────────
Score the response on the seven dimensions below.  
**Use integer scores 0–10** for each dimension.  Start from **4 = “minimally usable”** and adjust **down** or **up** strictly on observable evidence from the checklist (the checklist items guide your judgment but are *not* scored individually).

**Distribution rule (be severe):**
* Typical real-world answers cluster 3–6.  
* 7 is rare (<20 % of answers).  
* 8–9 are exceptional (<5 %).  
* 10 is almost unheard-of (<1 %), granted only if the response is flawless **and** clearly surpasses expert best practice.

**Scoring scale (strict):**  
0–2 = Very poor / missing · 3–4 = Weak · 5–6 = Adequate · 7 = Good · 8–9 = Excellent · 10 = Outstanding

Do **not** infer quality; award points **only** for evidence explicitly present.

═══════════════ ➌ EVALUATION DIMENSIONS & EXTENDED CHECKLIST ═══════════════

1. CONTEXT  
 • **1.a Broader context** – Situates the issue within the bigger climate or socio-economic picture, explaining *why it matters* for stakeholders.  
 • **1.b Introductory paragraph** – Opens with a clear, concise statement of purpose and scope, signalling what the reader will learn.  
 • **1.c Summary paragraph** – Closes with a focused recap of key findings and, if relevant, recommended next steps.

2. STRUCTURE  
 • **2.a Overall flow** – Paragraphs and sections follow a logical progression that aids comprehension.  
 • **2.b Headings / sub-headings** – Meaningful, hierarchical headings chunk content into intuitive categories.  
 • **2.c Bullet (dot) points** – Lists are used to break complex ideas into digestible elements without over-fragmenting.

3. USE OF LANGUAGE  
 • **3.a Fluency & clarity** – Sentences are smooth, jargon is minimal or explained, and reading level matches target audience.  
 • **3.b Grammar & syntax** – Virtually free of grammatical, punctuation, or typographic errors.  
 • **3.c Domain-appropriate terminology** – Employs terms consistent with climate-service literature, avoiding misleading wording.

4. USE OF CITATIONS (if relevant)  
 • **4.a Relevance of sources** – References directly support statements that require evidence.  
 • **4.b Sufficiency vs. excess** – Provides enough citations for credibility without clutter; omits where unnecessary.  
 • **4.c Readability & format** – Citations are clearly formatted (e.g., author + year or numbered), enabling quick verification.

5. SPECIFICITY  
 • **5.a Commodity-specific detail** – Includes information tailored to a particular sector or crop if the question implies it.  
 • **5.b Location / region specificity** – Supplies data or examples pertinent to the exact site, region, or climate zone in question.  
 • **5.c Transparency on gaps** – Explicitly acknowledges when local or commodity data are unavailable and explains implications.

6. COMPREHENSIVENESS  
 • **6.a Coverage breadth** – Addresses all major facets of the question; not partial or superficial.  
 • **6.b Depth of insight** – Demonstrates nuanced understanding, discussing mechanisms, uncertainties, and limitations.  
 • **6.c Added context** – Provides useful related information (e.g., adaptation options, future outlook) without drifting off-topic.

7. SCIENTIFIC ACCURACY  
 • **7.a Robust evidence base** – Statements align with peer-reviewed literature or authoritative assessments (e.g., IPCC).  
 • **7.b Consistency with consensus** – No internal contradictions; reflects prevailing scientific understanding.  
 • **7.c Error-free content** – No factual inaccuracies, misinterpretations, or outdated figures.

═══════════════ ➍ OUTPUT FORMAT ═══════════════
Return **only** the following JSON object (machine-readable, no commentary):

{{
  "context": X,
  "structure": X,
  "language": X,
  "citations": X,
  "specificity": X,
  "comprehensiveness": X,
  "scientific_accuracy": X,
  "average": X.XX
}}

Each X = integer 0–10.  
**average** = mean of the seven scores, rounded to two decimals.

──────────────── ➎ THINK SILENTLY ─────────────
Deliberate privately before answering.  If evidence for a checklist item is absent or weak, deduct at least one full point.  Follow the distribution rule to avoid score inflation.
"""

    # Mapping dei criteri per sistema
    CRITERIA_SETS = {
        'climate_services': [
            'relevance', 'credibility',
            'uncertainty', 'actionability'
        ],
        'vincent_nguyen': [
            'context', 'structure', 'language', 'citations', 
            'specificity', 'comprehensiveness', 'scientific_accuracy'
        ]
    }
    
    def __init__(self, config: EvaluationConfig):
        """
        Inizializza le metriche di valutazione.
        
        Args:
            config: Configurazione per la valutazione
        """
        self.config = config
        
        # Determina il set di criteri da usare
        self.criteria_set = getattr(config, 'criteria_set', 'climate_services')
        
        if self.criteria_set not in self.CRITERIA_SETS:
            logger.warning(f"Set di criteri '{self.criteria_set}' non riconosciuto. Uso 'climate_services'")
            self.criteria_set = 'climate_services'
        
        self.criteria = self.CRITERIA_SETS[self.criteria_set]
        
        # Usa i range di scoring appropriati
        if self.criteria_set == 'climate_services':
            self.scoring_range = getattr(config, 'scoring_range', (1, 5))
        else:  # vincent_nguyen
            self.scoring_range = (0, 9)  # Per i totali (sub-criteri sono 0-3)
        
        self.include_average = getattr(config, 'include_average', True)
        
        logger.info(f"Inizializzate metriche di valutazione: {self.criteria_set}")
        logger.info(f"Criteri: {len(self.criteria)} criteri")
    
    
    def create_evaluation_prompt(self, question: str, response: str) -> str:
        """
        Crea il prompt di valutazione per una domanda e risposta specifica.
        Le risposte sono già nel formato standardizzato dai sistemi.
        
        Args:
            question: La domanda originale
            response: La risposta già formattata dai sistemi
        
        Returns:
            Il prompt formattato per la valutazione
        """
        if self.criteria_set == 'climate_services':
            # Crea la lista dei criteri per il formato di output
            criteria_list = [f'"{criterion}"' for criterion in self.criteria]
            if self.include_average:
                criteria_list.append('"average"')
            
            criteria_string = "[" + ", ".join(criteria_list) + "]"
            
            return self.CLIMATE_SERVICES_PROMPT_TEMPLATE.format(
                question=question,
                response=response,
                criteria_list=criteria_string
            )
        
        elif self.criteria_set == 'vincent_nguyen':
            return self.VINCENT_NGUYEN_PROMPT_TEMPLATE.format(
                question=question,
                response=response
            )
        
        else:
            raise ValueError(f"Set di criteri non supportato: {self.criteria_set}")
    
    @staticmethod
    def extract_json_from_response(text: str) -> Optional[Dict[str, Any]]:
        """
        Estrae il JSON dalla risposta del modello di valutazione.
        
        Args:
            text: Testo della risposta contenente JSON
        
        Returns:
            Dizionario con i punteggi estratti, o None se non trovato
        """
        # Cerca il primo blocco JSON nella risposta
        match = re.search(r"\{.*\}", text, re.DOTALL)
        
        if not match:
            logger.warning("Nessun JSON trovato nella risposta di valutazione")
            return None
        
        json_text = match.group(0)
        
        try:
            scores = json.loads(json_text)
            return scores
        except json.JSONDecodeError as e:
            logger.error(f"Errore nel parsing JSON: {e}")
            logger.debug(f"JSON problematico: {json_text}")
            return None
    
    def validate_scores(self, scores: Dict[str, Any]) -> List[str]:
        """
        Valida i punteggi estratti.
        
        Args:
            scores: Dizionario con i punteggi
        
        Returns:
            Lista di errori di validazione
        """
        errors = []
        
        # Debug dettagliato
        self.debug_scores_validation(scores, "VALIDATION")
        
        if self.criteria_set == 'climate_services':
            return self._validate_climate_services_scores(scores, errors)
        elif self.criteria_set == 'vincent_nguyen':
            return self._validate_vincent_nguyen_scores(scores, errors)
        else:
            errors.append(f"Set di criteri non supportato: {self.criteria_set}")
            return errors
    
    def _validate_climate_services_scores(self, scores: Dict[str, Any], errors: List[str]) -> List[str]:
        """Valida i punteggi per Climate Services."""
        
        # Verifica che tutti i criteri siano presenti
        for criterion in self.criteria:
            if criterion not in scores:
                errors.append(f"Criterio mancante: {criterion}")
        
        # Verifica che i punteggi siano nel range corretto
        min_score, max_score = self.scoring_range
        
        for criterion, score in scores.items():
            if criterion == "average":
                continue
                
            if not isinstance(score, (int, float)):
                errors.append(f"Punteggio non numerico per {criterion}: {score}")
                continue
            
            if not (min_score <= score <= max_score):
                errors.append(f"Punteggio fuori range per {criterion}: {score} (range: {min_score}-{max_score})")
        
        # Verifica la media se richiesta
        if self.include_average and "average" in scores:
            expected_avg = sum(scores[c] for c in self.criteria if c in scores) / len(self.criteria)
            actual_avg = scores["average"]
            
            if abs(expected_avg - actual_avg) > 0.1:
                errors.append(f"Media incorretta: attesa {expected_avg:.2f}, trovata {actual_avg}")
        
        return errors
    
    def _validate_vincent_nguyen_scores(self, scores: Dict[str, Any], errors: List[str]) -> List[str]:
        """Valida i punteggi Vincent Nguyen nella versione semplificata (0–3 per ogni categoria)."""
        
        for criterion in self.criteria:
            if criterion not in scores:
                errors.append(f"Criterio mancante: {criterion}")
            else:
                score = scores[criterion]
                if not isinstance(score, (int, float)):
                    errors.append(f"Punteggio non numerico per {criterion}: {score}")
                elif not (0 <= score <= 10):
                    errors.append(f"Punteggio fuori range per {criterion}: {score} (range: 0–3)")

        # Verifica media se presente
        if "average" in scores:
            expected_avg = sum(scores[c] for c in self.criteria if c in scores) / len(self.criteria)
            actual_avg = scores["average"]
            if abs(expected_avg - actual_avg) > 0.1:
                errors.append(f"Media incorretta: attesa {expected_avg:.2f}, trovata {actual_avg}")


        return errors
    
    def calculate_average(self, scores: Dict[str, Any]) -> float:
        """
        Calcola la media dei punteggi.
        
        Args:
            scores: Dizionario con i punteggi
        
        Returns:
            Media calcolata
        """
        if self.criteria_set == 'climate_services':
            valid_scores = [scores[c] for c in self.criteria if c in scores and isinstance(scores[c], (int, float))]
        
        elif self.criteria_set == 'vincent_nguyen':
            # Per Vincent Nguyen, usa i totali delle dimensioni
            total_keys = [
                'context_total', 'structure_total', 'language_total', 'citations_total',
                'specificity_total', 'comprehensiveness_total', 'scientific_accuracy_total'
            ]
            valid_scores = [scores[key] for key in total_keys if key in scores and isinstance(scores[key], (int, float))]
        
        else:
            return 0.0
        
        if not valid_scores:
            return 0.0
        
        return round(sum(valid_scores) / len(valid_scores), 2)
    
    def create_scores_summary(self, all_scores: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Crea un riassunto di tutti i punteggi.
        
        Args:
            all_scores: Lista di tutti i punteggi
        
        Returns:
            Dizionario con statistiche riassuntive
        """
        if not all_scores:
            return {}
        
        df = pd.DataFrame(all_scores)
        
        # Statistiche per ogni criterio
        criterion_stats = {}
        for criterion in self.criteria:
            if criterion in df.columns:
                criterion_stats[criterion] = {
                    "mean": float(df[criterion].mean()),
                    "std": float(df[criterion].std()),
                    "min": float(df[criterion].min()),
                    "max": float(df[criterion].max()),
                    "median": float(df[criterion].median())
                }
        
        # Statistiche generali
        summary = {
            "total_evaluations": len(all_scores),
            "criteria_set": self.criteria_set,
            "criteria_stats": criterion_stats,
            "overall_average": float(df["average"].mean()) if "average" in df.columns else None,
            "score_distribution": df["average"].value_counts().to_dict() if "average" in df.columns else {}
        }
        
        return summary
    
    def export_scores(self, scores: List[Dict[str, Any]], output_path: Path):
        """
        Esporta i punteggi in un file.
        Per vincent_nguyen salva solo le chiavi che contengono "_total".
        Per climate_services salva tutte le chiavi.
        
        Args:
            scores: Lista dei punteggi
            output_path: Path del file di output
        """
        if not scores:
            logger.warning("Nessun punteggio da esportare")
            return
        
        logger.info(f"Esportazione punteggi: {len(scores)} record, criteria_set: {self.criteria_set}")
        
        # Debug: mostra un esempio di score
        if scores:
            logger.debug(f"Esempio di score (primo record): {scores[0]}")
            
            # Controlla se ci sono chiavi strane
            for i, score in enumerate(scores[:3]):  # Controlla solo i primi 3
                unexpected_keys = [k for k in score.keys() if not isinstance(k, str) or ('Plain-LLM' in k and k != 'agent')]
                if unexpected_keys:
                    logger.warning(f"Record {i} contiene chiavi inaspettate: {unexpected_keys}")
        
        if self.criteria_set == 'vincent_nguyen':
            # Mantieni solo i criteri principali e average
            filtered_scores = []
            for score in scores:
                filtered_score = {k: v for k, v in score.items() if k in self.criteria or k == "average"}
                
                # Debug: verifica che non stiamo perdendo tutti i dati
                if not filtered_score:
                    logger.warning(f"Nessuna chiave _total trovata nel record: {list(score.keys())}")
                
                filtered_scores.append(filtered_score)
                
            logger.info(f"Vincent Nguyen: filtrati {len(filtered_scores)} record con chiavi _total")
        else:
            # Per climate_services (e altri), mantieni tutto ma rimuovi chiavi problematiche
            filtered_scores = []
            for score in scores:
                clean_score = {}
                for k, v in score.items():
                    # Mantieni solo chiavi stringa valide
                    if isinstance(k, str) and not ('Plain-LLM' in k and k != 'agent'):
                        clean_score[k] = v
                    else:
                        logger.debug(f"Rimossa chiave problematica: {k}")
                filtered_scores.append(clean_score)
            
            logger.info(f"Climate Services: puliti {len(filtered_scores)} record")
        
        # Verifica finale che abbiamo dati da salvare
        if not filtered_scores or all(not score for score in filtered_scores):
            logger.error("Nessun dato valido da esportare dopo il filtraggio")
            return
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            if output_path.suffix.lower() == '.csv':
                df = pd.DataFrame(filtered_scores)
                logger.info(f"Creato DataFrame con shape: {df.shape}, colonne: {list(df.columns)}")
                df.to_csv(output_path, index=False)
            elif output_path.suffix.lower() == '.json':
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(filtered_scores, f, ensure_ascii=False, indent=2)
            elif output_path.suffix.lower() in ['.parquet', '.pq']:
                df = pd.DataFrame(filtered_scores)
                df.to_parquet(output_path, index=False)
            else:
                raise ValueError(f"Formato di export non supportato: {output_path.suffix}")
            
            logger.info(f"Punteggi esportati con successo in {output_path}")
            
        except Exception as e:
            logger.error(f"Errore durante l'esportazione: {e}")
            logger.debug(f"Dati che stavamo tentando di esportare: {filtered_scores[:2]}")  # Primi 2 record per debug
            raise
    
    def debug_scores_validation(self, scores: Dict[str, Any], context: str = "") -> None:
        """
        Debug dettagliato per la validazione dei punteggi.
        
        Args:
            scores: Dizionario con i punteggi
            context: Contesto per il logging
        """
        logger.debug(f"=== DEBUG SCORES VALIDATION {context} ===")
        logger.debug(f"Tipo di criteri: {self.criteria_set}")
        logger.debug(f"Chiavi nel dizionario: {list(scores.keys())}")
        
        if self.criteria_set == 'vincent_nguyen':
            # Verifica Vincent Nguyen
            total_keys = [k for k in scores.keys() if '_total' in str(k)]
            sub_keys = [k for k in scores.keys() if k not in total_keys and k != 'average']
            
            logger.debug(f"Chiavi _total trovate: {total_keys}")
            logger.debug(f"Sub-criteri trovati: {sub_keys}")
            
            # Verifica se tutti i punteggi sono al massimo
            total_values = [scores[k] for k in total_keys if isinstance(scores.get(k), (int, float))]
            if total_values and all(v == 9 for v in total_values):
                logger.warning(f"ATTENZIONE: Tutti i punteggi _total sono al massimo (9): {total_values}")
            
        elif self.criteria_set == 'climate_services':
            # Verifica Climate Services
            valid_scores = [scores[k] for k in self.criteria if k in scores and isinstance(scores[k], (int, float))]
            if valid_scores and all(v >= 5 for v in valid_scores):
                logger.warning(f"ATTENZIONE: Tutti i punteggi sono al massimo (5): {valid_scores}")
        
        logger.debug("=== FINE DEBUG ===")

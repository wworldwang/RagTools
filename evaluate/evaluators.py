from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np

class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, **kwargs) -> Dict[str, Any]:
        pass

class RetrievalEvaluator(BaseEvaluator):
    def evaluate(self, queries: List[str], ground_truths: List[List[str]], retrieved_results: List[List[Dict[str, Any]]], **kwargs) -> Dict[str, Any]:
        """
        评估检索质量
        """
        metrics = {
            'mrr': self._calculate_mrr(ground_truths, retrieved_results),
            'ndcg': self._calculate_ndcg(ground_truths, retrieved_results),
            'precision_at_1': self._calculate_precision_at_k(ground_truths, retrieved_results, k=1),
            'precision_at_3': self._calculate_precision_at_k(ground_truths, retrieved_results, k=3),
            'precision_at_5': self._calculate_precision_at_k(ground_truths, retrieved_results, k=5),
            'recall_at_1': self._calculate_recall_at_k(ground_truths, retrieved_results, k=1),
            'recall_at_3': self._calculate_recall_at_k(ground_truths, retrieved_results, k=3),
            'recall_at_5': self._calculate_recall_at_k(ground_truths, retrieved_results, k=5)
        }
        return metrics
    
    def _calculate_mrr(self, ground_truths: List[List[str]], retrieved_results: List[List[Dict[str, Any]]]) -> float:
        """
        计算平均倒数排名
        """
        mrr_scores = []
        for gt, results in zip(ground_truths, retrieved_results):
            retrieved_ids = [r['id'] for r in results]
            for i, doc_id in enumerate(retrieved_ids):
                if doc_id in gt:
                    mrr_scores.append(1 / (i + 1))
                    break
            else:
                mrr_scores.append(0)
        return np.mean(mrr_scores)
    
    def _calculate_ndcg(self, ground_truths: List[List[str]], retrieved_results: List[List[Dict[str, Any]]]) -> float:
        """
        计算归一化折损累积增益
        """
        ndcg_scores = []
        for gt, results in zip(ground_truths, retrieved_results):
            retrieved_ids = [r['id'] for r in results]
            dcg = 0
            idcg = 0
            
            # 计算DCG
            for i, doc_id in enumerate(retrieved_ids):
                if doc_id in gt:
                    dcg += 1 / np.log2(i + 2)
            
            # 计算IDCG
            for i in range(min(len(gt), len(results))):
                idcg += 1 / np.log2(i + 2)
            
            if idcg > 0:
                ndcg_scores.append(dcg / idcg)
            else:
                ndcg_scores.append(0)
        return np.mean(ndcg_scores)
    
    def _calculate_precision_at_k(self, ground_truths: List[List[str]], retrieved_results: List[List[Dict[str, Any]]], k: int) -> float:
        """
        计算precision@k
        """
        precisions = []
        for gt, results in zip(ground_truths, retrieved_results):
            retrieved_ids = [r['id'] for r in results[:k]]
            relevant_count = sum(1 for doc_id in retrieved_ids if doc_id in gt)
            precisions.append(relevant_count / k)
        return np.mean(precisions)
    
    def _calculate_recall_at_k(self, ground_truths: List[List[str]], retrieved_results: List[List[Dict[str, Any]]], k: int) -> float:
        """
        计算recall@k
        """
        recalls = []
        for gt, results in zip(ground_truths, retrieved_results):
            retrieved_ids = [r['id'] for r in results[:k]]
            relevant_count = sum(1 for doc_id in retrieved_ids if doc_id in gt)
            recalls.append(relevant_count / len(gt) if gt else 0)
        return np.mean(recalls)

class GenerationEvaluator(BaseEvaluator):
    def evaluate(self, queries: List[str], ground_truths: List[str], generated_answers: List[str], **kwargs) -> Dict[str, Any]:
        """
        评估生成质量
        """
        metrics = {
            'bleu': self._calculate_bleu(ground_truths, generated_answers),
            'rouge': self._calculate_rouge(ground_truths, generated_answers),
            'perplexity': self._calculate_perplexity(generated_answers)
        }
        return metrics
    
    def _calculate_bleu(self, ground_truths: List[str], generated_answers: List[str]) -> float:
        """
        计算BLEU分数
        """
        try:
            from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
            # 准备数据格式
            references = [[gt.split()] for gt in ground_truths]
            hypotheses = [ans.split() for ans in generated_answers]
            
            # 计算BLEU分数
            smoothie = SmoothingFunction().method4
            bleu_score = corpus_bleu(references, hypotheses, smoothing_function=smoothie)
            return bleu_score
        except ImportError:
            return 0.0
    
    def _calculate_rouge(self, ground_truths: List[str], generated_answers: List[str]) -> float:
        """
        计算ROUGE分数
        """
        try:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            scores = []
            
            for gt, ans in zip(ground_truths, generated_answers):
                score = scorer.score(gt, ans)
                scores.append((score['rouge1'].fmeasure + score['rouge2'].fmeasure + score['rougeL'].fmeasure) / 3)
            
            return np.mean(scores)
        except ImportError:
            return 0.0
    
    def _calculate_perplexity(self, generated_answers: List[str]) -> float:
        """
        计算困惑度
        """
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            # 使用小型模型计算困惑度
            model_name = 'distilgpt2'
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(model_name)
            
            perplexities = []
            for answer in generated_answers:
                inputs = tokenizer(answer, return_tensors='pt')
                with torch.no_grad():
                    outputs = model(**inputs, labels=inputs['input_ids'])
                    loss = outputs.loss
                    perplexity = torch.exp(loss).item()
                perplexities.append(perplexity)
            
            return np.mean(perplexities)
        except ImportError:
            return 0.0

class HallucinationEvaluator(BaseEvaluator):
    def evaluate(self, queries: List[str], ground_truths: List[str], generated_answers: List[str], **kwargs) -> Dict[str, Any]:
        """
        评估幻觉率
        """
        metrics = {
            'hallucination_rate': self._calculate_hallucination_rate(ground_truths, generated_answers)
        }
        return metrics
    
    def _calculate_hallucination_rate(self, ground_truths: List[str], generated_answers: List[str]) -> float:
        """
        简单计算幻觉率
        """
        hallucination_count = 0
        for gt, ans in zip(ground_truths, generated_answers):
            gt_tokens = set(gt.lower().split())
            ans_tokens = set(ans.lower().split())
            # 计算不在ground truth中的词占比
            hallucinated_tokens = ans_tokens - gt_tokens
            if hallucinated_tokens:
                hallucination_count += 1
        return hallucination_count / len(ground_truths)

class RAGEvaluator(BaseEvaluator):
    def __init__(self):
        self.retrieval_evaluator = RetrievalEvaluator()
        self.generation_evaluator = GenerationEvaluator()
        self.hallucination_evaluator = HallucinationEvaluator()
    
    def evaluate(self, queries: List[str], ground_truths: Dict[str, Any], retrieved_results: List[List[Dict[str, Any]]], generated_answers: List[str], **kwargs) -> Dict[str, Any]:
        """
        评估整个RAG系统
        """
        # 评估检索质量
        retrieval_metrics = self.retrieval_evaluator.evaluate(
            queries=queries,
            ground_truths=ground_truths['documents'],
            retrieved_results=retrieved_results
        )
        
        # 评估生成质量
        generation_metrics = self.generation_evaluator.evaluate(
            queries=queries,
            ground_truths=ground_truths['answers'],
            generated_answers=generated_answers
        )
        
        # 评估幻觉率
        hallucination_metrics = self.hallucination_evaluator.evaluate(
            queries=queries,
            ground_truths=ground_truths['answers'],
            generated_answers=generated_answers
        )
        
        # 计算整体评分
        overall_score = (
            0.4 * retrieval_metrics['mrr'] +
            0.3 * retrieval_metrics['ndcg'] +
            0.15 * generation_metrics['rouge'] +
            0.15 * (1 - hallucination_metrics['hallucination_rate'])
        )
        
        return {
            'overall_score': overall_score,
            'retrieval_metrics': retrieval_metrics,
            'generation_metrics': generation_metrics,
            'hallucination_metrics': hallucination_metrics
        }

def evaluate_rag(
    queries: List[str],
    ground_truths: Dict[str, Any],
    retrieved_results: List[List[Dict[str, Any]]],
    generated_answers: List[str],
    **kwargs
) -> Dict[str, Any]:
    """
    评估RAG系统性能
    """
    evaluator = RAGEvaluator()
    return evaluator.evaluate(
        queries=queries,
        ground_truths=ground_truths,
        retrieved_results=retrieved_results,
        generated_answers=generated_answers,
        **kwargs
    )

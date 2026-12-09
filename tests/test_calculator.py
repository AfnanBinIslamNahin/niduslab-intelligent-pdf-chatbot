"""Offline unit tests for the Step 15 calculation engine and RAG routing."""
import json
import unittest
from app.calculator import CalculationPlan, CalculationError, execute_plan
from app.answer_generator import answer_question, REFUSAL, LLMError


def chunk(formula_id, page=16):
    return {'id': f'formula_{formula_id}_c001', 'parent_id': f'formula_{formula_id}',
            'kind': 'formula', 'section': 'Test section', 'page': page,
            'label': '', 'text': 'Synthetic formula evidence for unit testing.', 'dense_score': 0.80, 'lexical_score': 0.20}


def plan(op, source, args):
    return {'status':'ready', 'operation':op, 'source_id':source['id'], 'arguments':args}


class CalculatorTests(unittest.TestCase):
    def test_operations(self):
        cases = [
            ('house_price','house_price',[[70],[5]],'$179,500.00'),
            ('house_price','house_price',[[90],[10]],'$214,000.00'),
            ('sigmoid','4.1.1',[[2]],'0.880797078'),
            ('sigmoid','4.1.1',[[-1000]],'= 0'),
            ('gradient_descent','2.3.1',[[5],[.1],[2]],'= 4.8'),
            ('bayes','2.2.1',[[.2],[.8],[.4]],'40.00%'),
            ('bayes_binary','2.2.1',[[.01],[.95],[.05]],'16.10%'),
            ('linear_prediction','3.1.1',[[3],[2],[5]],'= 13'),
            ('classification_metrics','classification_metrics',[[80],[40],[20],[9860]],'F1 = 160/220 = 72.73%'),
            ('knn_vote','knn_vote',[[4],[5]],'80.00%'),
            ('relu','relu',[[-3]],'= 0'),
            ('odds','odds',[[.8]],'= 4'),
            ('dot_product','dot_product',[[1,2],[3,4]],'Sum = 11'),
            ('expected_value','expected_value',[[0,4],[.25,.75]],'E[X] = 3'),
            ('variance','variance',[[0,4],[.25,.75]],'Variance = 3'),
            ('residual_mse','residual_mse',[[2,4],[1,2]],'= 2.5'),
            ('rmse_mae','rmse_mae',[[3,-4]],'MAE = mean(|residual|) = 3.5'),
        ]
        for op, fid, args, expected in cases:
            with self.subTest(operation=op, args=args):
                c = chunk(fid)
                answer, source = execute_plan(CalculationPlan.model_validate(plan(op,c,args)),[c])
                self.assertIn(expected, answer)
                self.assertEqual(source,c)

    def test_wrong_source_rejected(self):
        c = chunk('relu')
        with self.assertRaises(CalculationError):
            execute_plan(CalculationPlan.model_validate(plan('house_price',c,[[70],[5]])),[c])

    def test_invalid_arguments_rejected(self):
        cases = [('house_price','house_price',[[-1],[5]]),
                 ('bayes','2.2.1',[[.2],[.8],[0]]),
                 ('dot_product','dot_product',[[1,2],[3]]),
                 ('knn_vote','knn_vote',[[6],[5]]),
                 ('sigmoid','4.1.1',[[float('inf')]])]
        for op,fid,args in cases:
            with self.subTest(operation=op):
                c=chunk(fid)
                with self.assertRaises(CalculationError):
                    execute_plan(CalculationPlan.model_validate(plan(op,c,args)),[c])

    def test_rag_calculation(self):
        c = chunk('house_price')
        result = answer_question('Predict house price for 70 m2 and 5 years.',
            retrieve_fn=lambda q,top_k:[c],
            generate_fn=lambda p:json.dumps({'status':'calculation_required','answer':'','source_ids':[c['id']]}),
            plan_fn=lambda p:json.dumps(plan('house_price',c,[[70],[5]])))
        self.assertIn('$179,500.00',result['answer'])
        self.assertEqual(result['sources'][0]['page'],16)
        self.assertEqual(result['sources'][0]['type'],'formula')

    def test_refusal_unchanged(self):
        c=chunk('house_price')
        result=answer_question('Outside the book?',retrieve_fn=lambda q,top_k:[c],
            generate_fn=lambda p:json.dumps({'status':'insufficient','answer':'','source_ids':[]}))
        self.assertEqual(result,{'answer':REFUSAL,'sources':[]})

    def test_missing_inputs(self):
        c=chunk('house_price')
        result=answer_question('Calculate house price.',retrieve_fn=lambda q,top_k:[c],
            generate_fn=lambda p:json.dumps({'status':'calculation_required','answer':'','source_ids':[c['id']]}),
            plan_fn=lambda p:json.dumps({'status':'missing_inputs','operation':'','source_id':'','arguments':[]}))
        self.assertIn('missing numerical inputs',result['answer'])
        self.assertEqual(result['sources'],[])

    def test_text_answer_unchanged(self):
        c = chunk('house_price')
        c['text'] = 'The book explains the house price model.'

        # Keep this unit test offline: the verifier is injected as a deterministic
        # stub so this test checks answer routing, not Gemini network behaviour.
        def approve_test_answer(prompt):
            return json.dumps({
                'verdict': 'supported',
                'reason': 'The synthetic test evidence supports the test answer.',
                'unsupported_claims': []
            })

        result = answer_question(
            'Explain the model.',
            retrieve_fn=lambda q, top_k: [c],
            generate_fn=lambda p: json.dumps({
                'status': 'answered',
                'answer': 'The book explains the house price model.',
                'source_ids': [c['id']]
            }),
            review_fn=approve_test_answer
        )
        self.assertEqual(result['answer'], 'The book explains the house price model.')
        self.assertEqual(result['sources'][0]['type'], 'formula')

    def test_invalid_citation(self):
        c=chunk('house_price')
        with self.assertRaises(LLMError):
            answer_question('Question',retrieve_fn=lambda q,top_k:[c],
                generate_fn=lambda p:json.dumps({'status':'answered','answer':'Text','source_ids':['not_retrieved']}))

if __name__=='__main__':
    unittest.main()

"""Format evaluation script to test different data formats and measure response times."""

import json
import time
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any
import statistics

from src.baseline_rag.pipeline import create_pipeline
from src.baseline_rag.file_loader import FileLoader
from src.utils.config import Config
from src.utils.timer import Timer

class FormatEvaluator:
    """Evaluate different data formats for RAG pipeline performance."""
    
    def __init__(self):
        self.data_dir = Config.DATA_DIR
        self.test_query = "What do you recommend for something in Vegetarian?"
        self.evaluation_results = []
        
    def get_data_files(self) -> List[Dict[str, str]]:
        """Get all data files in the data directory."""
        files = []
        for file_path in self.data_dir.glob("*"):
            if file_path.is_file() and file_path.suffix in ['.json', '.jsonl', '.xlsx']:
                files.append({
                    'path': file_path,
                    'name': file_path.name,
                    'format': file_path.suffix[1:]  # Remove the dot
                })
        return files
    
    def evaluate_format(self, file_info: Dict[str, str], runs: int = 4) -> Dict[str, Any]:
        """
        Evaluate a specific data format measuring COMPLETE response time.
        
        Args:
            file_info: Dictionary containing file path, name, and format
            runs: Number of test runs per format
            
        Returns:
            Dictionary containing evaluation results
        """
        print(f"\n📊 Evaluating: {file_info['name']}")
        print(f"   Format: {file_info['format'].upper()}")
        
        response_times = []
        errors = []
        
        for run in range(runs):
            try:
                print(f"   Run {run + 1}/{runs}...", end=" ")
                
                # Measure COMPLETE response time from file to answer
                with Timer() as total_timer:
                    # Step 1: Load data
                    loader = FileLoader()
                    
                    if file_info['format'] == 'xlsx':
                        data = loader.load_excel(file_info['path'])
                    elif file_info['format'] == 'jsonl':
                        data = loader.load_jsonl(file_info['path'])
                    else:  # json
                        data = loader.load_json(file_info['path'])
                    
                    # Convert to documents list
                    if hasattr(data, 'to_dict'):
                        documents = data.to_dict('records')
                    else:
                        documents = data
                    
                    # Step 2: Create pipeline and index documents
                    pipeline = create_pipeline()
                    index_result = pipeline.index_documents(documents)
                    
                    if not index_result['success']:
                        raise Exception(f"Indexing failed: {index_result['message']}")
                    
                    # Step 3: Run test query
                    result = pipeline.query(
                        self.test_query,
                        return_detailed_timing=True
                    )
                    
                    if not result['success']:
                        raise Exception("Query failed")
                
                # This is the COMPLETE response time: Load + Index + Query
                complete_response_time = total_timer.elapsed
                response_times.append(complete_response_time)
                
                print(f"✓ {complete_response_time:.2f}s (COMPLETE)")
                
            except Exception as e:
                error_msg = str(e)
                errors.append(error_msg)
                print(f"✗ Error: {error_msg}")
        
        # Calculate statistics
        if response_times:
            return {
                'format_name': file_info['name'],
                'format_type': file_info['format'],
                'successful_runs': len(response_times),
                'total_runs': runs,
                'response_times': response_times,
                'average_time': statistics.mean(response_times),
                'min_time': min(response_times),
                'max_time': max(response_times),
                'std_dev': statistics.stdev(response_times) if len(response_times) > 1 else 0,
                'errors': errors,
                'success_rate': len(response_times) / runs
            }
        else:
            return {
                'format_name': file_info['name'],
                'format_type': file_info['format'],
                'successful_runs': 0,
                'total_runs': runs,
                'response_times': [],
                'average_time': 0,
                'errors': errors,
                'success_rate': 0,
                'failed': True
            }
    
    def run_evaluation(self, runs_per_format: int = 4) -> pd.DataFrame:
        """
        Run format evaluation on all data files.
        
        Args:
            runs_per_format: Number of test runs per format
            
        Returns:
            DataFrame with evaluation results
        """
        print("🚀 Starting Format Evaluation")
        print("=" * 50)
        print(f"Test Query: '{self.test_query}'")
        print(f"Runs per format: {runs_per_format}")
        print("=" * 50)
        
        data_files = self.get_data_files()
        print(f"Found {len(data_files)} data files to evaluate:")
        for i, file_info in enumerate(data_files, 1):
            print(f"   {i}. {file_info['name']} ({file_info['format'].upper()})")
        
        # Evaluate each format
        results = []
        for i, file_info in enumerate(data_files, 1):
            print(f"\n📁 {i}/{len(data_files)}")
            result = self.evaluate_format(file_info, runs_per_format)
            results.append(result)
            
            # Small delay between formats
            time.sleep(0.5)
        
        # Create summary DataFrame
        summary_data = []
        for result in results:
            if not result.get('failed', False):
                summary_data.append({
                    'SN': len(summary_data) + 1,
                    'Format Name': result['format_name'],
                    'Response Times (s)': ', '.join([f"{t:.2f}" for t in result['response_times']]),
                    'Average Time (s)': f"{result['average_time']:.2f}",
                    'Success Rate': f"{result['success_rate']:.1%}"
                })
            else:
                summary_data.append({
                    'SN': len(summary_data) + 1,
                    'Format Name': result['format_name'],
                    'Response Times (s)': 'Failed',
                    'Average Time (s)': 'N/A',
                    'Success Rate': '0%'
                })
        
        df = pd.DataFrame(summary_data)
        
        # Print results table
        self._print_results_table(df, results)
        
        # Save results
        self._save_results(results, df)
        
        return df
    
    def _print_results_table(self, df: pd.DataFrame, detailed_results: List[Dict]):
        """Print formatted results table."""
        print("\n" + "=" * 80)
        print("📊 FORMAT EVALUATION RESULTS")
        print("=" * 80)
        
        # Print the main table
        print(df.to_string(index=False))
        
        print("\n📈 Performance Analysis:")
        
        # Find best and worst performing formats
        successful_results = [r for r in detailed_results if not r.get('failed', False)]
        
        if successful_results:
            best_format = min(successful_results, key=lambda x: x['average_time'])
            worst_format = max(successful_results, key=lambda x: x['average_time'])
            
            print(f"   🏆 Fastest: {best_format['format_name']} ({best_format['average_time']:.2f}s avg)")
            print(f"   🐌 Slowest: {worst_format['format_name']} ({worst_format['average_time']:.2f}s avg)")
            
            # Calculate overall statistics
            all_times = []
            for result in successful_results:
                all_times.extend(result['response_times'])
            
            if all_times:
                print(f"   📊 Overall Stats:")
                print(f"      Mean: {statistics.mean(all_times):.2f}s")
                print(f"      Range: {min(all_times):.2f}s - {max(all_times):.2f}s")
                print(f"      Std Dev: {statistics.stdev(all_times):.2f}s")
        
        # Format-specific insights
        print(f"\n🔍 Format Insights:")
        json_results = [r for r in successful_results if r['format_type'] == 'json']
        jsonl_results = [r for r in successful_results if r['format_type'] == 'jsonl']
        xlsx_results = [r for r in successful_results if r['format_type'] == 'xlsx']
        
        if json_results:
            json_avg = statistics.mean([r['average_time'] for r in json_results])
            print(f"   📄 JSON files average: {json_avg:.2f}s")
        
        if jsonl_results:
            jsonl_avg = statistics.mean([r['average_time'] for r in jsonl_results])
            print(f"   📝 JSONL files average: {jsonl_avg:.2f}s")
        
        if xlsx_results:
            xlsx_avg = statistics.mean([r['average_time'] for r in xlsx_results])
            print(f"   📊 Excel files average: {xlsx_avg:.2f}s")
    
    def _save_results(self, detailed_results: List[Dict], summary_df: pd.DataFrame):
        """Save evaluation results to files."""
        timestamp = int(time.time())
        
        # Save detailed results as JSON
        results_file = Config.RESULTS_DIR / f"format_evaluation_{timestamp}.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                'evaluation_type': 'format_comparison',
                'test_query': self.test_query,
                'timestamp': timestamp,
                'detailed_results': detailed_results
            }, f, indent=2, ensure_ascii=False, default=str)
        
        # Save summary as CSV
        csv_file = Config.RESULTS_DIR / f"format_evaluation_summary_{timestamp}.csv"
        summary_df.to_csv(csv_file, index=False)
        
        print(f"\n💾 Results saved:")
        print(f"   Detailed: {results_file}")
        print(f"   Summary: {csv_file}")


def run_format_evaluation():
    """Run the format evaluation."""
    evaluator = FormatEvaluator()
    results_df = evaluator.run_evaluation(runs_per_format=4)
    return results_df


if __name__ == "__main__":
    run_format_evaluation()
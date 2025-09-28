from flask import Flask, render_template_string
import pandas as pd
import os

app = Flask(__name__)

CSV_PATH = os.path.join(os.path.dirname(__file__), 'leaderboard.csv')

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
	<meta charset="UTF-8">
	<title>Leaderboard</title>
	<meta http-equiv="refresh" content="5">
	<style>
		body { font-family: Arial, sans-serif; background: #f8f9fa; }
		table { border-collapse: collapse; width: 50%; margin: 40px auto; background: #fff; }
		th, td { border: 1px solid #ddd; padding: 8px; text-align: center; }
		th { background-color: #007bff; color: white; }
		tr:nth-child(even) { background-color: #f2f2f2; }
		caption { caption-side: top; font-size: 1.5em; margin-bottom: 10px; }
	</style>
</head>
<body>
	<table>
		<caption>Leaderboard</caption>
		<thead>
			<tr>
				{% for col in columns %}
				<th>{{ col }}</th>
				{% endfor %}
			</tr>
		</thead>
		<tbody>
			{% for row in rows %}
			<tr>
				{% for item in row %}
				<td>{{ item }}</td>
				{% endfor %}
			</tr>
			{% endfor %}
		</tbody>
	</table>
</body>
</html>
'''

@app.route('/')
def leaderboard():
	try:
		df = pd.read_csv(CSV_PATH)
		columns = df.columns.tolist()
		rows = []
		for row in df.itertuples(index=False):
			row_list = list(row)
			# Format the Accuracy column as .3f if present
			if 'Accuracy' in columns:
				acc_idx = columns.index('Accuracy')
				try:
					row_list[acc_idx] = f"{float(row_list[acc_idx]):.4f}"
				except Exception:
					pass
			rows.append(row_list)
	except Exception as e:
		columns = ['Error']
		rows = [[str(e)]]
	return render_template_string(HTML_TEMPLATE, columns=columns, rows=rows)

if __name__ == '__main__':
	app.run(debug=True, host='0.0.0.0', port=5000)

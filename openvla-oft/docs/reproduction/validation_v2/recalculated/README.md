# 既存結果の再集計

virtual_task_secを使用し、成功試行をタスク内で平均した後、タスクを等重みで平均。
成功ゼロのタスクは完遂時間を定義できないため除外し、件数とIDを明示。共通成功タスク・試行は別表。
旧ログを新しい保持・先読み方式で実行した結果に読み替えるものではありません。

## multisuite_pilot5

採用 600 試行。除外 0 バッチ。

|Suite|Overlap|Tasks|Episodes|SR task-equal %|Successful robot s task-equal|Successful tasks|
|---|---:|---:|---:|---:|---:|---:|
|Short|10%|30|150|34.00|61.5521|19|
|Short|25%|30|150|38.00|33.1509|19|
|Short|50%|30|150|42.67|26.8379|23|
|libero_10|10%|10|50|8.00|124.7667|3|
|libero_10|25%|10|50|18.00|108.7217|3|
|libero_10|50%|10|50|24.00|60.1090|5|
|libero_goal|10%|10|50|22.00|47.4860|5|
|libero_goal|25%|10|50|32.00|28.3560|5|
|libero_goal|50%|10|50|34.00|18.9393|7|
|libero_object|10%|10|50|58.00|76.9100|9|
|libero_object|25%|10|50|58.00|37.3504|9|
|libero_object|50%|10|50|64.00|32.3972|10|
|libero_spatial|10%|10|50|22.00|47.9742|5|
|libero_spatial|25%|10|50|24.00|30.3867|5|
|libero_spatial|50%|10|50|30.00|26.7875|6|

## multisuite_paper_scale

採用 360 試行。除外 1 バッチ。

|Suite|Overlap|Tasks|Episodes|SR task-equal %|Successful robot s task-equal|Successful tasks|
|---|---:|---:|---:|---:|---:|---:|
|Short|10%|3|90|40.00|59.2240|2|
|Short|25%|3|90|35.56|32.3156|3|
|Short|50%|3|90|44.44|32.4860|3|
|libero_10|10%|1|30|13.33|143.4125|1|
|libero_10|25%|1|30|26.67|93.3688|1|
|libero_10|50%|1|30|30.00|57.0667|1|
|libero_goal|10%|1|30|0.00|undefined|0|
|libero_goal|25%|1|30|3.33|35.3000|1|
|libero_goal|50%|1|30|83.33|18.1900|1|
|libero_object|10%|1|30|80.00|78.2896|1|
|libero_object|25%|1|30|83.33|41.7800|1|
|libero_object|50%|1|30|46.67|25.9679|1|
|libero_spatial|10%|1|30|40.00|40.1583|1|
|libero_spatial|25%|1|30|20.00|19.8667|1|
|libero_spatial|50%|1|30|3.33|53.3000|1|

## multisuite_4090_period_pilot5

採用 115 試行。除外 1 バッチ。

|Suite|Overlap|Tasks|Episodes|SR task-equal %|Successful robot s task-equal|Successful tasks|
|---|---:|---:|---:|---:|---:|---:|
|Short|10%|6|30|43.33|24.7723|4|
|Short|25%|6|30|80.00|15.5415|5|
|Short|50%|5|25|80.00|16.2175|4|
|libero_10|10%|2|10|70.00|65.8688|2|
|libero_10|25%|2|10|80.00|34.0017|2|
|libero_10|50%|2|10|20.00|22.9500|1|
|libero_goal|10%|2|10|50.00|23.3100|1|
|libero_goal|25%|2|10|100.00|14.0400|2|
|libero_goal|50%|1|5|100.00|12.7300|1|
|libero_object|10%|2|10|70.00|29.2646|2|
|libero_object|25%|2|10|90.00|17.6388|2|
|libero_object|50%|2|10|100.00|18.9000|2|
|libero_spatial|10%|2|10|10.00|17.2500|1|
|libero_spatial|25%|2|10|50.00|14.3500|1|
|libero_spatial|50%|2|10|50.00|14.3400|1|

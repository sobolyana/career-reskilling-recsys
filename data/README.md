# Дані та таблиці результатів

## `data/labeled/` — розмічені вибірки
- `profiles_v3.csv` — 92 позиції та 184 профілі переходів;
- `pool_v3_split.csv` — пул 4 186 пар «вимога – навичка» з розбиттям на навчальну, валідаційну та контрольну частини (Union-Find);
- `annotation_main_human.csv` — ручна розмітка пар «вимога – навичка»;
- `train_raw.csv`, `train_manual.csv` — навчальні вибірки до та після ручної перевірки позитивних міток Gemini;
- `vacancy_labeling_tun2_human.csv`, `vacancy_labeling_tun2_key.csv` — 25 налаштувальних сценаріїв підбору вакансій;
- `vacancy_labeling_human.csv`, `vacancy_labeling_key.csv`, `vacancy_labeling_c050_human.csv`, `vacancy_labeling_c050_key.csv` — 30 контрольних сценаріїв для конфігурацій `A` і `D`;
- `course_labeling_human.csv`, `course_labeling_key.csv`, `course_labeling_r2_human.csv`, `course_labeling_r2_key.csv` — 310 пар «навичка – курс» із ручною розміткою.

## `data/results/` — підсумкові результати експериментів
- `val_scores_ft.csv`, `val_scores_cross.csv`, `test_scores.csv`, `test_results.csv` — метрики 8 конфігурацій нейромереж;
- `vacancy_alpha_grid.json`, `fronts_by_step.json`, `nsga2_per_step_check.json` — побудова фронтів Парето та перевірка алгоритмом NSGA-II;
- `vacancy_control_AD.json`, `final_table_skills_courses.json`, `system_versions.json` — фінальне контрольне порівняння конфігурацій `A–D`.

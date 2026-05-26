-- ============================================================
-- SQL Practice Problems for DS/ML Interviews
-- 20 problems, increasing difficulty. Answers included.
-- ============================================================


-- ── EASY ─────────────────────────────────────────────────────

-- P1. Find the second highest salary.
SELECT MAX(salary) AS second_highest
FROM employees
WHERE salary < (SELECT MAX(salary) FROM employees);

-- Better: handles ties properly
SELECT DISTINCT salary
FROM employees
ORDER BY salary DESC
LIMIT 1 OFFSET 1;


-- P2. Count users who signed up each month in 2024.
SELECT
    DATE_TRUNC('month', signup_date) AS month,
    COUNT(*) AS new_users
FROM users
WHERE signup_date >= '2024-01-01' AND signup_date < '2025-01-01'
GROUP BY 1
ORDER BY 1;


-- P3. Find duplicate email addresses.
SELECT email, COUNT(*) AS occurrences
FROM users
GROUP BY email
HAVING COUNT(*) > 1;


-- P4. Find the top 3 products by revenue.
SELECT product_id, SUM(amount) AS total_revenue
FROM orders
GROUP BY product_id
ORDER BY total_revenue DESC
LIMIT 3;


-- P5. Find users who have never placed an order.
SELECT u.id, u.name
FROM users u
LEFT JOIN orders o ON u.id = o.user_id
WHERE o.user_id IS NULL;


-- ── MEDIUM ────────────────────────────────────────────────────

-- P6. Retention: find users who were active in both Jan and Feb 2024.
WITH jan_users AS (
    SELECT DISTINCT user_id FROM events
    WHERE event_date BETWEEN '2024-01-01' AND '2024-01-31'
),
feb_users AS (
    SELECT DISTINCT user_id FROM events
    WHERE event_date BETWEEN '2024-02-01' AND '2024-02-29'
)
SELECT COUNT(*) AS retained_users
FROM jan_users
WHERE user_id IN (SELECT user_id FROM feb_users);


-- P7. Running total of daily signups.
SELECT
    signup_date,
    COUNT(*) AS daily_signups,
    SUM(COUNT(*)) OVER (ORDER BY signup_date) AS cumulative_signups
FROM users
GROUP BY signup_date
ORDER BY signup_date;


-- P8. Rank products by revenue within each category.
SELECT
    category,
    product_name,
    SUM(revenue) AS total_revenue,
    RANK() OVER (PARTITION BY category ORDER BY SUM(revenue) DESC) AS rank_in_category
FROM sales
GROUP BY category, product_name
ORDER BY category, rank_in_category;


-- P9. Find the department with the highest average salary.
SELECT department, AVG(salary) AS avg_salary
FROM employees
GROUP BY department
ORDER BY avg_salary DESC
LIMIT 1;


-- P10. Month-over-month revenue change.
WITH monthly AS (
    SELECT DATE_TRUNC('month', order_date) AS month, SUM(amount) AS revenue
    FROM orders GROUP BY 1
)
SELECT
    month,
    revenue,
    LAG(revenue) OVER (ORDER BY month) AS prev_revenue,
    ROUND(
        (revenue - LAG(revenue) OVER (ORDER BY month))
        / NULLIF(LAG(revenue) OVER (ORDER BY month), 0) * 100, 1
    ) AS mom_growth_pct
FROM monthly;


-- P11. Find the first purchase date for each user, and the gap to second purchase.
WITH ranked AS (
    SELECT
        user_id,
        order_date,
        ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_date) AS rn
    FROM orders
),
first_two AS (
    SELECT user_id,
           MAX(CASE WHEN rn = 1 THEN order_date END) AS first_purchase,
           MAX(CASE WHEN rn = 2 THEN order_date END) AS second_purchase
    FROM ranked
    WHERE rn <= 2
    GROUP BY user_id
)
SELECT
    user_id,
    first_purchase,
    second_purchase,
    second_purchase - first_purchase AS days_to_second_purchase
FROM first_two;


-- P12. Pivot: show total revenue per product for Q1, Q2, Q3, Q4.
SELECT
    product_id,
    SUM(CASE WHEN EXTRACT(QUARTER FROM order_date) = 1 THEN amount ELSE 0 END) AS Q1,
    SUM(CASE WHEN EXTRACT(QUARTER FROM order_date) = 2 THEN amount ELSE 0 END) AS Q2,
    SUM(CASE WHEN EXTRACT(QUARTER FROM order_date) = 3 THEN amount ELSE 0 END) AS Q3,
    SUM(CASE WHEN EXTRACT(QUARTER FROM order_date) = 4 THEN amount ELSE 0 END) AS Q4
FROM orders
WHERE EXTRACT(YEAR FROM order_date) = 2024
GROUP BY product_id;


-- ── HARD ──────────────────────────────────────────────────────

-- P13. Median salary by department (no MEDIAN function in standard SQL).
SELECT
    department,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY salary) AS median_salary
FROM employees
GROUP BY department;


-- P14. Consecutive active days — find users with 3+ consecutive active days.
WITH ranked AS (
    SELECT
        user_id,
        activity_date,
        activity_date - INTERVAL '1 day' * ROW_NUMBER() OVER (
            PARTITION BY user_id ORDER BY activity_date
        ) AS grp
    FROM (SELECT DISTINCT user_id, activity_date FROM user_activity) t
),
streaks AS (
    SELECT user_id, grp, COUNT(*) AS streak_len
    FROM ranked
    GROUP BY user_id, grp
)
SELECT DISTINCT user_id
FROM streaks
WHERE streak_len >= 3;


-- P15. Cohort analysis: for each signup month, what % of users were active 30/60/90 days later?
WITH cohorts AS (
    SELECT
        user_id,
        DATE_TRUNC('month', signup_date) AS cohort_month
    FROM users
),
activity AS (
    SELECT DISTINCT user_id, activity_date FROM user_events
)
SELECT
    c.cohort_month,
    COUNT(DISTINCT c.user_id) AS cohort_size,
    COUNT(DISTINCT CASE
        WHEN a.activity_date BETWEEN c.cohort_month + 30 AND c.cohort_month + 37
        THEN a.user_id END) * 100.0 / COUNT(DISTINCT c.user_id) AS day30_retention,
    COUNT(DISTINCT CASE
        WHEN a.activity_date BETWEEN c.cohort_month + 60 AND c.cohort_month + 67
        THEN a.user_id END) * 100.0 / COUNT(DISTINCT c.user_id) AS day60_retention
FROM cohorts c
LEFT JOIN activity a ON c.user_id = a.user_id
GROUP BY 1
ORDER BY 1;


-- P16. Find employees who earn more than the average salary in their department.
SELECT name, department, salary
FROM employees e
WHERE salary > (
    SELECT AVG(salary)
    FROM employees
    WHERE department = e.department   -- correlated subquery
);

-- More efficient with window functions:
SELECT name, department, salary
FROM (
    SELECT *, AVG(salary) OVER (PARTITION BY department) AS dept_avg
    FROM employees
) t
WHERE salary > dept_avg;


-- P17. Find the most common sequence of two consecutive pages in a user session.
WITH page_pairs AS (
    SELECT
        user_id,
        session_id,
        page AS current_page,
        LEAD(page) OVER (PARTITION BY user_id, session_id ORDER BY event_time) AS next_page
    FROM page_views
)
SELECT current_page, next_page, COUNT(*) AS frequency
FROM page_pairs
WHERE next_page IS NOT NULL
GROUP BY 1, 2
ORDER BY 3 DESC
LIMIT 10;


-- P18. Calculate 7-day rolling average of daily active users.
WITH dau AS (
    SELECT activity_date, COUNT(DISTINCT user_id) AS active_users
    FROM user_events
    GROUP BY activity_date
)
SELECT
    activity_date,
    active_users,
    AVG(active_users) OVER (
        ORDER BY activity_date
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS rolling_7d_avg
FROM dau
ORDER BY activity_date;


-- P19. Find the top 10% of users by spend in each country.
SELECT user_id, country, total_spend
FROM (
    SELECT
        user_id,
        country,
        SUM(amount) AS total_spend,
        NTILE(10) OVER (PARTITION BY country ORDER BY SUM(amount) DESC) AS decile
    FROM orders o
    JOIN users u ON o.user_id = u.id
    GROUP BY user_id, country
) t
WHERE decile = 1;


-- P20. Session analysis: find sessions longer than 30 minutes (session = gap > 30 min = new session).
WITH gaps AS (
    SELECT
        user_id,
        event_time,
        LAG(event_time) OVER (PARTITION BY user_id ORDER BY event_time) AS prev_time,
        CASE
            WHEN event_time - LAG(event_time) OVER (PARTITION BY user_id ORDER BY event_time)
                 > INTERVAL '30 minutes'
            OR LAG(event_time) OVER (PARTITION BY user_id ORDER BY event_time) IS NULL
            THEN 1 ELSE 0
        END AS new_session
    FROM user_events
),
sessions AS (
    SELECT *, SUM(new_session) OVER (PARTITION BY user_id ORDER BY event_time) AS session_id
    FROM gaps
)
SELECT
    user_id,
    session_id,
    MIN(event_time) AS session_start,
    MAX(event_time) AS session_end,
    MAX(event_time) - MIN(event_time) AS session_duration
FROM sessions
GROUP BY user_id, session_id
HAVING MAX(event_time) - MIN(event_time) > INTERVAL '30 minutes'
ORDER BY session_duration DESC;

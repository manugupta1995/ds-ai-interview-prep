# SQL — Fundamentals & Window Functions

---

## 1. JOINs — The Most Tested Topic

**Q: What is the difference between INNER, LEFT, RIGHT, and FULL OUTER JOIN?**
> 🟢 Easy — but always draw it out

```sql
-- INNER JOIN: only matching rows from both tables
SELECT u.name, o.amount
FROM users u
INNER JOIN orders o ON u.id = o.user_id;

-- LEFT JOIN: all rows from left, matching from right (NULL if no match)
-- Use case: find users who have NEVER ordered
SELECT u.name, o.amount
FROM users u
LEFT JOIN orders o ON u.id = o.user_id
WHERE o.user_id IS NULL;   -- churned users with zero orders

-- FULL OUTER JOIN: all rows from both, NULLs where no match
-- Use case: reconciliation reports

-- SELF JOIN: join table with itself
-- Use case: find employees who earn more than their manager
SELECT e.name AS employee, m.name AS manager
FROM employees e
JOIN employees m ON e.manager_id = m.id
WHERE e.salary > m.salary;
```

---

## 2. GROUP BY + HAVING

**Q: What's the difference between WHERE and HAVING?**
> 🟢 Easy — but frequently confused

```sql
-- WHERE filters BEFORE aggregation (operates on rows)
-- HAVING filters AFTER aggregation (operates on groups)

-- Find product categories with avg revenue > 1000
SELECT 
    category,
    COUNT(*) AS num_orders,
    AVG(revenue) AS avg_revenue,
    SUM(revenue) AS total_revenue
FROM orders
WHERE status = 'completed'          -- filter rows first
GROUP BY category
HAVING AVG(revenue) > 1000          -- then filter groups
ORDER BY total_revenue DESC;
```

---

## 3. Window Functions — The Most Important SQL Skill for DS Roles

**Q: Explain window functions. What's the difference from GROUP BY?**
> 🟡 Medium — tested heavily at L5+

GROUP BY collapses rows. Window functions compute across rows **without** collapsing them.

```sql
-- Running total of revenue
SELECT 
    date,
    revenue,
    SUM(revenue) OVER (ORDER BY date) AS running_total,
    AVG(revenue) OVER (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_7day_avg
FROM daily_sales;

-- Rank users by revenue within each country
SELECT 
    user_id,
    country,
    revenue,
    RANK() OVER (PARTITION BY country ORDER BY revenue DESC) AS country_rank,
    DENSE_RANK() OVER (PARTITION BY country ORDER BY revenue DESC) AS dense_rank,
    ROW_NUMBER() OVER (PARTITION BY country ORDER BY revenue DESC) AS row_num
FROM users;

-- RANK vs DENSE_RANK vs ROW_NUMBER:
-- Scores:  100, 90, 90, 80
-- RANK:      1,  2,  2,  4   (gap after tie)
-- DENSE_RANK:1,  2,  2,  3   (no gap)
-- ROW_NUMBER:1,  2,  3,  4   (always unique)
```

**LAG / LEAD — most common in DS interviews:**
```sql
-- Month-over-month growth rate
SELECT 
    month,
    revenue,
    LAG(revenue, 1) OVER (ORDER BY month) AS prev_month_revenue,
    ROUND(
        (revenue - LAG(revenue, 1) OVER (ORDER BY month)) 
        / NULLIF(LAG(revenue, 1) OVER (ORDER BY month), 0) * 100, 
        2
    ) AS mom_growth_pct
FROM monthly_revenue;

-- Day-over-day churn: find users who were active yesterday but not today
SELECT DISTINCT yesterday.user_id
FROM daily_active_users yesterday
LEFT JOIN daily_active_users today 
    ON yesterday.user_id = today.user_id 
    AND today.date = yesterday.date + INTERVAL '1 day'
WHERE yesterday.date = CURRENT_DATE - 1
  AND today.user_id IS NULL;
```

---

## 4. CTEs (Common Table Expressions)

**Q: When do you use a CTE vs a subquery?**
> 🟡 Medium

```sql
-- CTE — readable, reusable within the query
WITH 
monthly_revenue AS (
    SELECT 
        DATE_TRUNC('month', order_date) AS month,
        SUM(amount) AS revenue
    FROM orders
    WHERE status = 'completed'
    GROUP BY 1
),
growth AS (
    SELECT 
        month,
        revenue,
        LAG(revenue) OVER (ORDER BY month) AS prev_revenue
    FROM monthly_revenue
)
SELECT 
    month,
    revenue,
    ROUND((revenue - prev_revenue) / prev_revenue * 100, 1) AS growth_pct
FROM growth
WHERE prev_revenue IS NOT NULL;
```

**Recursive CTE — org hierarchy:**
```sql
WITH RECURSIVE org_tree AS (
    -- Base case: CEO (no manager)
    SELECT id, name, manager_id, 0 AS level
    FROM employees
    WHERE manager_id IS NULL
    
    UNION ALL
    
    -- Recursive case
    SELECT e.id, e.name, e.manager_id, ot.level + 1
    FROM employees e
    JOIN org_tree ot ON e.manager_id = ot.id
)
SELECT * FROM org_tree ORDER BY level, name;
```

---

## 5. NULL Handling

**Q: What is NULL and how does it behave in aggregations?**
> 🟢 Easy — but gotchas everywhere

```sql
-- NULL is NOT a value — it's the absence of a value
-- NULL != NULL   → NULL (use IS NULL / IS NOT NULL)
-- NULL + 5       → NULL
-- COUNT(col)     skips NULLs; COUNT(*) counts all rows
-- AVG/SUM        ignore NULLs

SELECT 
    COUNT(*) AS total_rows,
    COUNT(score) AS non_null_scores,     -- skips NULLs
    AVG(score) AS avg_score,             -- ignores NULLs
    AVG(COALESCE(score, 0)) AS avg_with_zero_fill  -- treats NULL as 0
FROM exam_results;

-- NULLIF — return NULL if two values are equal (avoid division by zero)
SELECT revenue / NULLIF(users, 0) AS revenue_per_user
FROM metrics;

-- COALESCE — return first non-NULL value
SELECT COALESCE(mobile_phone, home_phone, 'no phone') AS contact_phone
FROM customers;
```

---

## 6. Indexes & Query Optimization

**Q: A query is slow. Walk me through how you'd diagnose it.**
> 🔴 Hard — asked for senior roles

```sql
-- Step 1: EXPLAIN ANALYZE to see execution plan
EXPLAIN ANALYZE
SELECT * FROM events WHERE user_id = 12345 AND event_date > '2024-01-01';

-- Look for: Seq Scan (bad on large tables), Index Scan (good), rows/cost estimates

-- Step 2: Add index if missing
CREATE INDEX idx_events_user_date ON events(user_id, event_date);
-- Composite index: put equality column first, range column second

-- Step 3: Avoid functions on indexed columns
-- BAD:
SELECT * FROM orders WHERE YEAR(order_date) = 2024;
-- GOOD:
SELECT * FROM orders WHERE order_date BETWEEN '2024-01-01' AND '2024-12-31';

-- Step 4: Avoid SELECT * — fetch only needed columns
-- Step 5: Use EXISTS instead of IN for large subqueries
-- BAD (for large subqueries):
SELECT * FROM users WHERE id IN (SELECT user_id FROM premium_subscriptions);
-- GOOD:
SELECT * FROM users u WHERE EXISTS (
    SELECT 1 FROM premium_subscriptions p WHERE p.user_id = u.id
);
```

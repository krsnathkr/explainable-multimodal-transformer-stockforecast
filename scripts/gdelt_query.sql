SELECT
  -- 1. Format Date
  PARSE_DATE('%Y%m%d', SUBSTR(CAST(DATE AS STRING), 0, 8)) AS event_date,

  -- 2. Tag the specific company
  CASE
    WHEN V2Organizations LIKE '%Berkshire Hathaway%' THEN 'BRKB'
    WHEN V2Organizations LIKE '%Goldman Sachs%' THEN 'GS'
    WHEN V2Organizations LIKE '%JPMorgan%' THEN 'JPM'
    WHEN V2Organizations LIKE '%Micron Technology%' THEN 'MU'
    WHEN V2Organizations LIKE '%Microsoft%' THEN 'MSFT'
  END AS ticker,

  -- 3. Get Sentiment
  AVG(CAST(SPLIT(V2Tone, ',')[OFFSET(0)] AS FLOAT64)) AS avg_sentiment,
  COUNT(*) AS article_volume

FROM
  `gdelt-bq.gdeltv2.gkg_partitioned`

WHERE
  -- CHANGE THESE DATES FOR EACH RUN!
  -- Run 1: '2020-10-01' to '2020-12-31'
  -- Run 2: '2021-01-01' to '2021-12-31'
  -- Run 3: '2022-01-01' to '2022-12-31'
  -- ...up to 2025
  _PARTITIONDATE BETWEEN '2021-01-01' AND '2021-12-31'

  -- Financial News Only
  AND V2Themes LIKE '%ECON_STOCKMARKET%'

  -- Filter for ALL your companies at once
  AND (
    V2Organizations LIKE '%Berkshire Hathaway%' OR
    V2Organizations LIKE '%Goldman Sachs%' OR
    V2Organizations LIKE '%JPMorgan%' OR
    V2Organizations LIKE '%Micron Technology%' OR
    V2Organizations LIKE '%Microsoft%'
  )

GROUP BY
  event_date, ticker
ORDER BY
  event_date ASC
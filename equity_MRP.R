source("./syntax/function.R")

capa <- read_parquet("./data/capacity_average.parquet") 
f_DAC <- read_csv("../CA_adoption/data/tr_high.csv")
DAC <- read_csv("../CA_adoption/data/raw/mrptractresults_currentadoption.csv") %>%
              mutate(GEOID = str_sub(ca.tract, 10)) %>% 
              dplyr::select(-ca.tract)


DAC <- DAC %>% 
  left_join(f_DAC, by = "GEOID") %>% 
  mutate(i_PS = PS - current_PS,
         i_HP = HP - current_HP,
         i_EV = EV - current_EV,
         i_IC = IC - current_IC) %>% 
  dplyr::select(GEOID, i_PS, i_HP, i_EV, i_IC, 
                current_PS, current_HP, current_EV, current_IC)




load("./data/acs.RData")


df2 <- capa %>% 
  left_join(DAC, by = "GEOID") %>% 
  left_join(data, by = "GEOID") %>% 
  mutate(diff = abs((total.y - total_units)/total.y)) %>% 
  filter(diff < 0.15)


df2 <- capa %>% 
  left_join(DAC, by = "GEOID") %>% 
  left_join(data, by = "GEOID") 


### mapping
ca_tracts <- tracts(state = "CA", year = 2024) %>%   # use ACS 2024 geometry
  st_transform(4326)       


df_map <- ca_tracts %>%
  left_join(df2, by = "GEOID")


ggplot(df_map) +
  geom_sf(aes(fill = load_capacity_wmean), color = NA) +
  scale_fill_viridis_c(option = "plasma") +
  labs(
    title = "Load Capacity (Weighted Mean) — California Census Tracts",
    fill = "Load Capacity"
  ) +
  theme_minimal(base_size = 16)


ggplot(df_map) +
  geom_sf(aes(fill = pv_capacity_wmean), color = NA) +
  scale_fill_viridis_c() +
  labs(
    title = "PV Capacity (Weighted Mean)",
    fill = "PV Capacity"
  ) +
  theme_minimal(base_size = 16)


ggplot(df_map) +
  geom_sf(aes(fill = pv_capacity_opflex_wmean), color = NA) +
  scale_fill_viridis_c() +
  labs(
    title = "PV Capacity (Weighted Mean)",
    fill = "PV Capacity"
  ) +
  theme_minimal(base_size = 16)


df2 %>% 
  ggplot() +
  geom_point(aes(y = total.y, x = total_units))+
  geom_abline(color = "blue")


### feature importance
predictors <- df2 %>% 
  dplyr::select(-load_capacity_wmean,
                -pv_capacity_wmean,
                -pv_capacity_opflex_wmean,
                -total_units, -total.y,-diff,
                -GEOID) %>%
  mutate(across(everything(), as.numeric))

colSums(is.na(predictors))

predictors <- predictors %>% dplyr::select(where(~ !all(is.na(.x))))

df_clean <- df2 %>% 
  dplyr::select(load_capacity_wmean,
                pv_capacity_wmean,
                pv_capacity_opflex_wmean) %>%
  bind_cols(predictors) %>%
  drop_na()

X <- scale(df_clean %>% 
             dplyr::select(-load_capacity_wmean,
                           -pv_capacity_wmean,
                           -pv_capacity_opflex_wmean))

colSums(is.na(X))


library(randomForest)

rf_load  <- randomForest(X, df_clean$load_capacity_wmean, importance = TRUE)
rf_pv    <- randomForest(X, df_clean$pv_capacity_wmean, importance = TRUE)
rf_opflex <- randomForest(X, df_clean$pv_capacity_opflex_wmean, importance = TRUE)


imp_load   <- importance(rf_load)[, "%IncMSE"]
imp_pv     <- importance(rf_pv)[, "%IncMSE"]
imp_opflex <- importance(rf_opflex)[, "%IncMSE"]

importance_df <- data.frame(
  variable = colnames(X),
  load_capacity = imp_load,
  pv_capacity = imp_pv,
  pv_capacity_opflex = imp_opflex
)

importance_df %>% arrange(desc(load_capacity)) %>% head(20)
importance_df %>% arrange(desc(pv_capacity)) %>% head(20)
importance_df %>% arrange(desc(pv_capacity_opflex)) %>% head(20)


### descriptive statistics
df3 <- df2 %>% 
  dplyr::select(-total_units, -total.y,-diff, -GEOID) %>%
  drop_na() 


df3 <- df2 %>% 
  dplyr::select(-total_units, -total.y, -GEOID) %>%
  drop_na() 


responses <- c(
  "load_capacity_wmean",
  "pv_capacity_wmean",
  "pv_capacity_opflex_wmean"
)


predictors <- df3 %>%
  select(-load_capacity_wmean,
         -pv_capacity_wmean,
         -pv_capacity_opflex_wmean) %>%
  select(where(is.numeric)) %>%
  names()


df_long_scatter <- df3 %>%
  pivot_longer(
    cols = all_of(predictors),
    names_to = "predictor",
    values_to = "predictor_value"
  ) %>%
  pivot_longer(
    cols = all_of(responses),
    names_to = "response",
    values_to = "response_value"
  )


ggplot(df_long_scatter,
       aes(x = predictor_value,
           y = response_value)) +
  geom_point(alpha = 0.4) +
  geom_smooth(method = "lm", se = TRUE, color = "blue") +
  facet_grid(response ~ predictor, scales = "free") +
  labs(
    x = "Predictor value",
    y = "Response value",
    title = "Scatterplots: predictors vs response variables"
  ) +
  theme_minimal() +
  theme(
    strip.text.x = element_text(size = 8),
    strip.text.y = element_text(size = 10)
  )


corr_df <- map_df(
  responses,
  function(resp) {
    map_df(
      predictors,
      function(pred) {
        broom::tidy(
          cor.test(df3[[resp]], df3[[pred]])
        ) %>%
          mutate(response = resp,
                 predictor = pred)
      }
    )
  }
)


ggplot(corr_df,
       aes(x = reorder(predictor,estimate),
           y = estimate,
           ymin = conf.low,
           ymax = conf.high,
           color = response)) +
  geom_pointrange(position = position_dodge(width = 0.5)) +
  coord_flip() +
  labs(
    x = "Predictor",
    y = "Correlation coefficient",
    color = "Response variable",
    title = "Correlations between responses and predictors (95% CI)"
  ) +
  theme_minimal(
    base_size = 16
  )




### modeling 
# 1. Put response variable names in a vector
responses <- c(
  "load_capacity_wmean",
  "pv_capacity_wmean",
  "pv_capacity_opflex_wmean"
)


df_clean <- df2 %>%
  dplyr::select(-total_units, -total.y, -diff, -GEOID) %>%
  mutate(across(everything(), as.numeric)) %>%
  drop_na() %>%
  mutate(
    across(
      .cols = -all_of(responses),
      .fns = ~ as.numeric(scale(.x))
    )
  )


df_clean <- df2 %>%
  dplyr::select(-total_units, -total.y, -GEOID) %>%
  mutate(across(everything(), as.numeric)) %>%
  drop_na() %>%
  mutate(
    across(
      .cols = -all_of(responses),
      .fns = ~ as.numeric(scale(.x))
    )
  )


predictors <- df_clean %>%
  select(where(is.numeric)) %>%
  select(-all_of(responses)) %>%
  names()


# 2. Fit one linear model per response
models <- map(
  responses,
  ~ lm(
    reformulate(
      predictors,   # dynamically generated predictor list
      response = .x
    ),
    data = df_clean
  )
)


names(models) <- responses

# 3. Tidy coefficients with confidence intervals
coef_df <- map2_df(
  models,
  names(models),
  ~ tidy(.x, conf.int = TRUE) %>%
    mutate(response = .y)
)

# 4. Remove intercept for plotting (optional)
coef_df_plot <- coef_df %>%
  filter(term != "(Intercept)")

# 5. Plot coefficients with 95% CI error bars
ggplot(coef_df_plot %>% 
         filter(response != "pv_capacity_wmean"),
       aes(x = reorder(term, estimate), y = estimate,
           ymin = conf.low, ymax = conf.high,
           color = response)) +
  geom_pointrange(position = position_dodge(width = 0.5)) +
  coord_flip() +
  labs(
    x = "Predictor",
    y = "Coefficient estimate",
    color = "Response",
    title = "Regression coefficients with 95% CIs"
  ) +
  theme_minimal(
    base_size = 16
  )



"""Tiny i18n shim for the dashboard UI strings.

Two languages: English (`en`) and Turkish (`tr`). Strings are looked up by a
short stable key. Missing keys fall back to English (which holds the canonical
strings) so partial translations don't crash anything.

Use ``set_lang('tr')`` (called from streamlit_app's sidebar) to flip the active
locale; ``t(key)`` reads it from the module-level state.

This is intentionally not framework-grade i18n — no plural rules, no
format-spec keying. The dashboard's vocabulary is small enough that a flat
dict is the right tool. Add keys as you add UI text.
"""
from __future__ import annotations

_active_lang = "en"


# Turkish localizations of the standard analyst rating scale. We pair the
# Turkish term with the English original in parentheses because the English
# terms are the lingua franca of Turkish equity research desks — readers know
# them either way and the dual form makes the terminology unambiguous.
#
# Same shape as runner.RATING_INFO: code → (label, description, band).
RATINGS_TR: dict[str, tuple[str, str, str]] = {
    "STRONG BUY":   ("Güçlü Al (Strong Buy)",
                     "Maksimum kanaatle uzun (long) pozisyon; anlamlı düzeyde aşırı büyüklükte pozisyon al.",
                     "bullish"),
    "OVERWEIGHT":   ("Aşırı Ağırlık (Overweight)",
                     "Yükselişte (bullish) — varlığı kıyas endeks ağırlığından FAZLA tut.",
                     "bullish"),
    "BUY":          ("Al (Buy)",
                     "Yükselişte (bullish) — pozisyon biriktir veya uzun (long) pozisyon aç.",
                     "bullish"),
    "HOLD":         ("Tut (Hold)",
                     "Yön belirtmiyor — mevcut pozisyon büyüklüğünü koru.",
                     "neutral"),
    "NEUTRAL":      ("Nötr (Neutral)",
                     "Kıyas endeksi ile eşit ağırlık (equal-weight); güçlü görüş yok.",
                     "neutral"),
    "UNDERWEIGHT":  ("Az Ağırlık (Underweight)",
                     "Düşüşte (bearish) — varlığı kıyas endeks ağırlığından AZ tut.",
                     "bearish"),
    "SELL":         ("Sat (Sell)",
                     "Düşüşte (bearish) — pozisyonu azalt veya kapat.",
                     "bearish"),
    "STRONG SELL":  ("Güçlü Sat (Strong Sell)",
                     "Maksimum kanaatle kısa (short) pozisyon; agresif şekilde azalt veya short pozisyon aç.",
                     "bearish"),
}


TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        # ---- sidebar ----
        "ui_lang_label":       "🌐 Language / Dil",
        "active_preset":       "Active preset",
        "no_presets_warn":     "No presets — create one in **Watchlists**.",
        "nav_dashboard":       "📊 Dashboard",
        "nav_run":             "▶️ Run Analysis",
        "nav_watchlists":      "📋 Watchlists",
        "nav_history":         "📚 History",
        "nav_settings":        "⚙️ Settings",
        "tickers_count":       "{n_tickers} tickers · {n_analysts} analysts",
        "cost_per_run":        "~${cost:.4f}/run · deep: `{deep}`",
        # ---- dashboard ----
        "dashboard_title":     "📊 Dashboard",
        "metric_runs":         "Total runs (cached)",
        "metric_cost":         "Total est. cost",
        "metric_bullish":      "Bullish decisions",
        "metric_bearish":      "Bearish decisions",
        "no_analyses":         "No analyses yet. Head to **Run Analysis** to start.",
        "ratings_glossary":    "ℹ️ What do the ratings mean?",
        "ratings_intro":       ("trade-check uses the standard 5-tier analyst rating scale. "
                                "**Overweight** ≈ Buy (hold MORE than the asset's index weight); "
                                "**Underweight** ≈ Sell (hold LESS); **Hold/Neutral** = no directional view."),
        "section_distribution":"Decision distribution",
        "section_cost_time":   "Cost over time (cumulative)",
        "section_recent":      "Recent analyses",
        # ---- run page ----
        "run_title":           "▶️ Run Analysis",
        "select_preset_warn":  "Select or create a preset first.",
        "ticker_source":       "Ticker source",
        "trade_date":          "Trade date",
        "trade_date_help":     "Analysts simulate 'today' as this date. Future data is never fetched.",
        "preset_label":        "(Preset: {name})",
        "tickers_label":       "**Tickers** (one per line — edit freely; this list is what actually runs)",
        "tickers_help":        ("Yahoo Finance format. Stocks: NVDA, AAPL.  Crypto: BTC-USD, SOL-USD.  "
                                "Futures: BZ=F (Brent oil), GC=F (gold), SI=F (silver).  BIST: THYAO.IS."),
        "save_group_expander": "💾 Save these tickers as a group",
        "group_name":          "Group name",
        "group_name_ph":       "e.g. AI Plays",
        "group_desc":          "Description (optional)",
        "save_group_btn":      "Save group",
        "group_saved":         "Group '{name}' saved with {n} tickers.",
        "group_name_required": "Group name required.",
        "no_tickers_to_save":  "No tickers to save.",
        "could_not_save":      "Could not save: {err}",
        "per_run_overrides":   "**Per-run overrides** (don't save to preset)",
        "bb_rounds":           "Bull/Bear rounds",
        "bb_rounds_help":      "More rounds = deeper debate but more deep-LLM calls and bigger context.",
        "risk_rounds":         "Risk rounds",
        "analysts_override":   "Analysts (override)",
        "analysts_help":       "Fundamentals auto-skipped for crypto/futures/FX regardless.",
        "force_rerun":         "Force re-run (ignore cache)",
        "force_rerun_help":    "Rerun even if a cached result exists for the same (ticker, date, models, rounds, analysts).",
        "run_button":          "🚀 Run",
        "add_at_least_one":    "Add at least one ticker.",
        "cache_precheck":      "Cache pre-check (✅ = will skip unless forced):",
        "running_n":           "Running {n} ticker(s)…",
        "currently":           "**Currently:** `{name}`",
        "stats_line":          "⏱ {elapsed:.0f}s   ·   💬 {llm} LLM calls   ·   🔧 {tool} tool calls",
        "ticker_failed":       "❌ {ticker} failed: {err}",
        "ticker_done":         "✓ **{ticker}** ({tag})",
        "tag_cache":           "cache hit",
        "tag_fresh":           "fresh run, {sec:.0f}s",
        "all_done":            "Done",
        "output_language":     "Analysis language (TR/EN)",
        "output_language_help": "Language the analyst reports and final decision will be written in.",
        # ---- history page ----
        "history_title":       "📚 History",
        "no_cached":           "No cached analyses yet.",
        "filter_ticker":       "Filter by ticker",
        "filter_action":       "Filter by action",
        "filter_all":          "(all)",
        "open_analysis":       "Open analysis #",
        "delete_analysis":     "🗑️ Delete this analysis",
        "download_pdf":        "📄 Download styled PDF report",
        "download_json":       "📦 Download raw JSON",
        # ---- watchlists page ----
        "watchlists_title":    "📋 Watchlists & Presets",
        "tab_edit":            "✏️ Edit preset",
        "tab_new":              "➕ New preset",
        "tab_groups":          "📁 Ticker groups",
        "groups_caption":      "Saved ticker lists, decoupled from any LLM config. Use these in the Run Analysis page to pick a watchlist independently of which preset is active.",
        "no_groups_yet":       "No saved groups yet. Save one from the **Run Analysis** page (under \"Save these tickers as a group\"), or create one below.",
        "create_new_group":    "**Create a new group**",
        "create_group_btn":    "Create group",
        "preset_name":         "Name",
        "preset_desc":         "Description",
        "tickers_input":       "Tickers (one per line)",
        "analysts":            "Analysts",
        "save_changes":        "💾 Save changes",
        "delete":              "🗑️ Delete",
        "save_preset":         "💾 Save",
        "duplicate_preset":    "📋 Duplicate",
        "create_preset":       "➕ Create preset",
        "preset_saved":        "Saved.",
        "preset_duplicated":   "Duplicated.",
        "preset_deleted":      "Deleted.",
        "name_required":       "Name required.",
        "tickers_required":    "At least one ticker required.",
        "models_required":     "Both deep and quick model names required.",
        "quick_section":       "**Quick role (high-volume, ~12-15 calls/run)**",
        "deep_section":        "**Deep role (2 calls/run — Research Manager + Portfolio Manager)**",
        "provider":            "Provider",
        "model":               "Model",
        "backend_url":         "Backend URL (optional)",
        "deep_provider_label": "Provider (blank = same as Quick)",
        "deep_url_label":      "Backend URL (blank = same as Quick)",
        "estimated_cost":      "Estimated cost per ticker run: **${cost:.4f}** (deep + quick combined)",
        # ---- settings page ----
        "settings_title":      "⚙️ Settings",
        "env_section":         "Environment",
        "env_caption":         "Edit these in the project's `.env` file, then restart the dashboard.",
        "cache_section":       "Cache / database",
        "db_path":             "DB path: `{path}`",
        "metric_cached":       "Cached analyses",
        "metric_total_cost":   "Total est. cost stored",
        "btn_reprocess":       "🔄 Reprocess cache (apply latest logic to old rows)",
        "btn_clear_pool":      "⚠️ Clear graph instance cache (frees memory)",
        "reprocess_done":      "Reprocessed {total} rows · action_verb changed: {ac} · cost changed: {cc} · steps rebuilt: {sr} · state-shape fixed: {sn}",
        "pool_cleared":        "In-memory graph instances cleared.",
        "rates_section":       "Known deep model rates (USD per 1M tokens)",
    },
    "tr": {
        # ---- sidebar ----
        "ui_lang_label":       "🌐 Dil / Language",
        "active_preset":       "Aktif preset",
        "no_presets_warn":     "Preset yok — **İzleme Listeleri** sayfasından bir tane oluştur.",
        "nav_dashboard":       "📊 Panel",
        "nav_run":             "▶️ Analizi Çalıştır",
        "nav_watchlists":      "📋 İzleme Listeleri",
        "nav_history":         "📚 Geçmiş",
        "nav_settings":        "⚙️ Ayarlar",
        "tickers_count":       "{n_tickers} sembol · {n_analysts} analist",
        "cost_per_run":        "~${cost:.4f}/çalıştırma · deep: `{deep}`",
        # ---- dashboard ----
        "dashboard_title":     "📊 Panel",
        "metric_runs":         "Toplam çalıştırma (önbellekli)",
        "metric_cost":         "Toplam tahmini maliyet",
        "metric_bullish":      "Yükseliş (Bullish) kararları",
        "metric_bearish":      "Düşüş (Bearish) kararları",
        "no_analyses":         "Henüz analiz yok. Başlamak için **Analizi Çalıştır**a git.",
        "ratings_glossary":    "ℹ️ Derecelendirmeler (ratings) ne anlama geliyor?",
        "ratings_intro":       ("trade-check standart 5 kademeli analist derecelendirme (rating) ölçeğini kullanır. "
                                "**Aşırı Ağırlık (Overweight)** ≈ Al (Buy) — varlığı endeks ağırlığından FAZLA tut; "
                                "**Az Ağırlık (Underweight)** ≈ Sat (Sell) — DAHA AZ tut; "
                                "**Tut (Hold) / Nötr (Neutral)** = yön belirtmiyor."),
        "section_distribution":"Karar dağılımı",
        "section_cost_time":   "Zaman içinde maliyet (kümülatif)",
        "section_recent":      "Son analizler",
        # ---- run page ----
        "run_title":           "▶️ Analizi Çalıştır",
        "select_preset_warn":  "Önce bir preset seç veya oluştur.",
        "ticker_source":       "Sembol kaynağı",
        "trade_date":          "Analiz tarihi",
        "trade_date_help":     "Analistler 'bugünü' bu tarih olarak simüle eder. Gelecek veri asla çekilmez.",
        "preset_label":        "(Preset: {name})",
        "tickers_label":       "**Semboller** (her satıra bir tane — serbestçe düzenle; çalışacak liste budur)",
        "tickers_help":        ("Yahoo Finance formatı. Hisseler: NVDA, AAPL.  Kripto: BTC-USD, SOL-USD.  "
                                "Vadeli: BZ=F (Brent petrol), GC=F (altın), SI=F (gümüş).  BIST: THYAO.IS."),
        "save_group_expander": "💾 Bu sembolleri bir grup olarak kaydet",
        "group_name":          "Grup adı",
        "group_name_ph":       "ör. AI Plays",
        "group_desc":          "Açıklama (isteğe bağlı)",
        "save_group_btn":      "Grubu kaydet",
        "group_saved":         "'{name}' grubu {n} sembol ile kaydedildi.",
        "group_name_required": "Grup adı gerekli.",
        "no_tickers_to_save":  "Kaydedilecek sembol yok.",
        "could_not_save":      "Kaydedilemedi: {err}",
        "per_run_overrides":   "**Çalıştırma bazlı geçersiz kılmalar** (preset'e kaydedilmez)",
        "bb_rounds":           "Boğa/Ayı turu",
        "bb_rounds_help":      "Daha fazla tur = daha derin tartışma ama daha çok deep LLM çağrısı ve büyük bağlam.",
        "risk_rounds":         "Risk turu",
        "analysts_override":   "Analistler (override)",
        "analysts_help":       "Kripto/vadeli/FX için Fundamentals analisti otomatik atlanır.",
        "force_rerun":         "Yeniden çalıştır (önbelleği yoksay)",
        "force_rerun_help":    "Aynı (sembol, tarih, modeller, tur, analistler) için önbellek sonucu olsa bile yeniden çalıştır.",
        "run_button":          "🚀 Çalıştır",
        "add_at_least_one":    "En az bir sembol ekle.",
        "cache_precheck":      "Önbellek ön kontrolü (✅ = zorlanmadıkça atlanacak):",
        "running_n":           "{n} sembol çalıştırılıyor…",
        "currently":           "**Şu anda:** `{name}`",
        "stats_line":          "⏱ {elapsed:.0f}sn   ·   💬 {llm} LLM çağrısı   ·   🔧 {tool} tool çağrısı",
        "ticker_failed":       "❌ {ticker} başarısız: {err}",
        "ticker_done":         "✓ **{ticker}** ({tag})",
        "tag_cache":           "önbellek isabeti",
        "tag_fresh":           "yeni çalıştırma, {sec:.0f}sn",
        "all_done":            "Tamamlandı",
        "output_language":     "Analiz dili (TR/EN)",
        "output_language_help": "Analist raporlarının ve nihai kararın yazılacağı dil.",
        # ---- history page ----
        "history_title":       "📚 Geçmiş",
        "no_cached":           "Henüz önbelleğe alınmış analiz yok.",
        "filter_ticker":       "Sembole göre filtrele",
        "filter_action":       "İşleme göre filtrele",
        "filter_all":          "(tümü)",
        "open_analysis":       "Analizi aç #",
        "delete_analysis":     "🗑️ Bu analizi sil",
        "download_pdf":        "📄 Stillenmiş PDF raporu indir",
        "download_json":       "📦 Ham JSON indir",
        # ---- watchlists page ----
        "watchlists_title":    "📋 İzleme Listeleri & Preset'ler",
        "tab_edit":            "✏️ Preset düzenle",
        "tab_new":              "➕ Yeni preset",
        "tab_groups":          "📁 Sembol grupları",
        "groups_caption":      "Herhangi bir LLM konfigürasyonundan bağımsız, kayıtlı sembol listeleri. Analizi Çalıştır sayfasında hangi preset aktif olduğundan bağımsız izleme listesi seçmek için kullan.",
        "no_groups_yet":       "Henüz kayıtlı grup yok. **Analizi Çalıştır** sayfasından (\"Bu sembolleri grup olarak kaydet\") veya aşağıdan birini oluştur.",
        "create_new_group":    "**Yeni bir grup oluştur**",
        "create_group_btn":    "Grup oluştur",
        "preset_name":         "Ad",
        "preset_desc":         "Açıklama",
        "tickers_input":       "Semboller (her satıra bir tane)",
        "analysts":            "Analistler",
        "save_changes":        "💾 Değişiklikleri kaydet",
        "delete":              "🗑️ Sil",
        "save_preset":         "💾 Kaydet",
        "duplicate_preset":    "📋 Çoğalt",
        "create_preset":       "➕ Preset oluştur",
        "preset_saved":        "Kaydedildi.",
        "preset_duplicated":   "Çoğaltıldı.",
        "preset_deleted":      "Silindi.",
        "name_required":       "Ad gerekli.",
        "tickers_required":    "En az bir sembol gerekli.",
        "models_required":     "Hem deep hem quick model adı gerekli.",
        "quick_section":       "**Quick rolü (yüksek hacimli, çalıştırma başına ~12-15 çağrı)**",
        "deep_section":        "**Deep rolü (çalıştırma başına 2 çağrı — Research Manager + Portfolio Manager)**",
        "provider":            "Sağlayıcı",
        "model":               "Model",
        "backend_url":         "Backend URL (isteğe bağlı)",
        "deep_provider_label": "Sağlayıcı (boş = Quick ile aynı)",
        "deep_url_label":      "Backend URL (boş = Quick ile aynı)",
        "estimated_cost":      "Sembol başına tahmini maliyet: **${cost:.4f}** (deep + quick toplam)",
        # ---- settings page ----
        "settings_title":      "⚙️ Ayarlar",
        "env_section":         "Ortam değişkenleri",
        "env_caption":         "Bunları projenin `.env` dosyasında düzenle, sonra panoyu yeniden başlat.",
        "cache_section":       "Önbellek / veritabanı",
        "db_path":             "DB yolu: `{path}`",
        "metric_cached":       "Önbellekteki analizler",
        "metric_total_cost":   "Saklanan toplam tahmini maliyet",
        "btn_reprocess":       "🔄 Önbelleği yeniden işle (eski satırlara güncel mantığı uygula)",
        "btn_clear_pool":      "⚠️ Graf örnek önbelleğini temizle (bellek serbestler)",
        "reprocess_done":      "{total} satır işlendi · action_verb değişen: {ac} · maliyet değişen: {cc} · adımlar yeniden inşa: {sr} · state-shape düzeltilen: {sn}",
        "pool_cleared":        "Bellekteki graf örnekleri temizlendi.",
        "rates_section":       "Bilinen deep model fiyatları (1M token başına USD)",
    },
}


def set_lang(lang: str) -> None:
    global _active_lang
    _active_lang = "tr" if (lang or "").lower().startswith("tr") else "en"


def get_lang() -> str:
    return _active_lang


def t(key: str, **fmt) -> str:
    """Look up `key` in the active locale; fall back to English if missing.
    Format args are applied via str.format if provided."""
    val = TRANSLATIONS.get(_active_lang, {}).get(key)
    if val is None:
        val = TRANSLATIONS["en"].get(key, key)
    if fmt:
        try:
            return val.format(**fmt)
        except (KeyError, IndexError):
            return val
    return val

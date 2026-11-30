// SPDX-FileCopyrightText: 2026 birdman311
// SPDX-License-Identifier: MIT

#include "yuzu/configuration/configure_look_dialog.h"

#include <QApplication>
#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QFile>
#include <QFileDialog>
#include <QFontComboBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QImageReader>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QTabWidget>
#include <QVBoxLayout>

#include "qt_common/config/uisettings.h"
#include "yuzu/construct_looks.h"

namespace {
void SelectData(QComboBox* combo, const QString& data) {
    const int index = combo->findData(data);
    if (index >= 0) {
        combo->setCurrentIndex(index);
    }
}

QStringList Lines(const QPlainTextEdit* edit) {
    QStringList out;
    for (const QString& line : edit->toPlainText().split(QLatin1Char('\n'))) {
        if (!line.trimmed().isEmpty()) {
            out << line.trimmed();
        }
    }
    return out;
}
} // namespace

ConfigureLookDialog::ConfigureLookDialog(const ConstructLooks::Look& start,
                                         const QString& restore_theme_, QWidget* parent)
    : QDialog(parent), look{start}, restore_theme{restore_theme_} {
    setWindowTitle(tr("Customize Look"));
    setMinimumWidth(560);
    auto* layout = new QVBoxLayout(this);

    auto* about = new QFormLayout;
    name_edit = new QLineEdit;
    name_edit->setMaxLength(80);
    author_edit = new QLineEdit;
    author_edit->setMaxLength(80);
    base_combo = new QComboBox;
    for (const auto& theme : UISettings::themes) {
        base_combo->addItem(QString::fromUtf8(theme.first), QString::fromUtf8(theme.second));
    }
    about->addRow(tr("Name"), name_edit);
    about->addRow(tr("Made by"), author_edit);
    about->addRow(tr("Builds on"), base_combo);
    layout->addLayout(about);

    auto* tabs = new QTabWidget;
    layout->addWidget(tabs, 1);

    // Colours
    auto* colors_page = new QWidget;
    auto* color_form = new QFormLayout(colors_page);
    color_form->addRow(new QLabel(tr("These recolour the Construct theme (\"Builds on: Construct\").")));
    background_button = AddColorButton(tr("Background"), &background, color_form);
    panel_button = AddColorButton(tr("Panels and lines"), &panel, color_form);
    text_button = AddColorButton(tr("Text"), &text, color_form);
    accent_button = AddColorButton(tr("Accent (gold)"), &accent, color_form);
    glow_button = AddColorButton(tr("Glow (teal)"), &glow, color_form);
    tabs->addTab(colors_page, tr("Colours"));

    // Glyph ribbons
    auto* glyph_page = new QWidget;
    auto* glyph_form = new QFormLayout(glyph_page);
    ribbons_check = new QCheckBox(tr("Show the scrolling glyphs"));
    top_check = new QCheckBox(tr("In the menu bar (top)"));
    bottom_check = new QCheckBox(tr("In the status bar (bottom)"));
    secrets_check = new QCheckBox(tr("Rare gold secret messages"));
    speed_slider = new QSlider(Qt::Horizontal);
    speed_slider->setRange(0, 120);
    glyph_form->addRow(ribbons_check);
    glyph_form->addRow(top_check);
    glyph_form->addRow(bottom_check);
    glyph_form->addRow(secrets_check);
    glyph_form->addRow(tr("Speed"), speed_slider);
    ribbon_color_button = AddColorButton(tr("Glyph colour"), &ribbon_color, glyph_form);
    top_messages_edit = new QPlainTextEdit;
    bottom_messages_edit = new QPlainTextEdit;
    for (auto* edit : {top_messages_edit, bottom_messages_edit}) {
        edit->setPlaceholderText(tr("One message per line (letters and spaces). Empty = Construct's own."));
        edit->setFixedHeight(70);
    }
    glyph_form->addRow(tr("Top messages"), top_messages_edit);
    glyph_form->addRow(tr("Bottom messages"), bottom_messages_edit);
    tabs->addTab(glyph_page, tr("Glyphs"));

    // Background
    auto* bg_page = new QWidget;
    auto* bg_form = new QFormLayout(bg_page);
    auto* bg_row = new QHBoxLayout;
    bg_image_label = new QLabel;
    auto* bg_choose = new QPushButton(tr("Choose picture or GIF..."));
    auto* bg_remove = new QPushButton(tr("Remove"));
    bg_row->addWidget(bg_image_label, 1);
    bg_row->addWidget(bg_choose);
    bg_row->addWidget(bg_remove);
    bg_form->addRow(tr("Picture"), bg_row);
    fit_combo = new QComboBox;
    fit_combo->addItem(tr("Fill (crop)"), QStringLiteral("cover"));
    fit_combo->addItem(tr("Fit (whole picture)"), QStringLiteral("contain"));
    fit_combo->addItem(tr("Stretch"), QStringLiteral("stretch"));
    fit_combo->addItem(tr("Center (actual size)"), QStringLiteral("center"));
    fit_combo->addItem(tr("Tile"), QStringLiteral("tile"));
    bg_form->addRow(tr("Fit"), fit_combo);
    opacity_slider = new QSlider(Qt::Horizontal);
    opacity_slider->setRange(0, 100);
    bg_form->addRow(tr("Strength"), opacity_slider);
    auto* items_row = new QHBoxLayout;
    items_label = new QLabel;
    auto* add_text = new QPushButton(tr("Add text..."));
    auto* add_sticker = new QPushButton(tr("Add sticker..."));
    auto* clear_items = new QPushButton(tr("Remove all"));
    items_row->addWidget(items_label, 1);
    items_row->addWidget(add_text);
    items_row->addWidget(add_sticker);
    items_row->addWidget(clear_items);
    bg_form->addRow(tr("Text and stickers"), items_row);
    auto* items_hint = new QLabel(tr("Move, turn and size them with \"Edit on Window\": click one, "
                                     "drag it, or use G (move), R (turn) and S (size)."));
    items_hint->setWordWrap(true);
    bg_form->addRow(items_hint);
    tabs->addTab(bg_page, tr("Background"));

    // Font and corners
    auto* font_page = new QWidget;
    auto* font_form = new QFormLayout(font_page);
    custom_font_check = new QCheckBox(tr("Use my own font"));
    font_combo = new QFontComboBox;
    font_size_spin = new QSpinBox;
    font_size_spin->setRange(0, 40);
    font_size_spin->setSpecialValueText(tr("Theme size"));
    corner_spin = new QSpinBox;
    corner_spin->setRange(-1, 30);
    corner_spin->setSpecialValueText(tr("Theme corners"));
    corner_spin->setSuffix(tr(" px"));
    font_form->addRow(custom_font_check);
    font_form->addRow(tr("Font"), font_combo);
    font_form->addRow(tr("Font size"), font_size_spin);
    font_form->addRow(tr("Rounded corners"), corner_spin);
    tabs->addTab(font_page, tr("Font"));
    connect(custom_font_check, &QCheckBox::toggled, font_combo, &QWidget::setEnabled);

    // Advanced
    auto* extra_page = new QWidget;
    auto* extra_layout = new QVBoxLayout(extra_page);
    extra_layout->addWidget(new QLabel(tr("Extra Qt style sheet rules, for anything the other tabs "
                                          "do not cover:")));
    extra_edit = new QPlainTextEdit;
    extra_edit->setPlaceholderText(QStringLiteral("QPushButton { border: 2px solid #ff00ff; }"));
    extra_layout->addWidget(extra_edit);
    tabs->addTab(extra_page, tr("Advanced"));

    auto* buttons = new QHBoxLayout;
    auto* reset = new QPushButton(tr("Start from Construct"));
    auto* preview = new QPushButton(tr("Preview"));
    auto* edit_window = new QPushButton(tr("Edit on Window"));
    edit_window->setToolTip(tr("Save, then click the parts of the main window to style them and "
                               "move your text and stickers with the mouse. It starts when "
                               "Settings closes."));
    auto* save = new QPushButton(tr("Save"));
    auto* cancel = new QPushButton(tr("Cancel"));
    save->setDefault(true);
    buttons->addWidget(reset);
    buttons->addStretch(1);
    buttons->addWidget(preview);
    buttons->addWidget(edit_window);
    buttons->addWidget(save);
    buttons->addWidget(cancel);
    layout->addLayout(buttons);

    connect(bg_choose, &QPushButton::clicked, this, [this] {
        if (PickImage(&bg_image, tr("Choose a background picture or GIF"))) {
            UpdateImageLabels();
        }
    });
    connect(bg_remove, &QPushButton::clicked, this, [this] {
        bg_image.clear();
        UpdateImageLabels();
    });
    connect(add_text, &QPushButton::clicked, this, [this] {
        bool ok = false;
        const QString words = QInputDialog::getText(this, tr("Add text"), tr("Text"),
                                                    QLineEdit::Normal, QString(), &ok);
        if (ok && !words.trimmed().isEmpty() && items.size() < 64) {
            ConstructLooks::LookItem item;
            item.kind = ConstructLooks::LookItem::Kind::Text;
            item.text = words.left(500);
            item.color = text;
            item.z = static_cast<int>(items.size());
            items.append(item);
            UpdateImageLabels();
        }
    });
    connect(add_sticker, &QPushButton::clicked, this, [this] {
        QByteArray bytes;
        if (items.size() < 64 && PickImage(&bytes, tr("Choose a sticker or logo"))) {
            ConstructLooks::LookItem item;
            item.kind = ConstructLooks::LookItem::Kind::Image;
            item.image = bytes;
            item.z = static_cast<int>(items.size());
            items.append(item);
            UpdateImageLabels();
        }
    });
    connect(clear_items, &QPushButton::clicked, this, [this] {
        items.clear();
        UpdateImageLabels();
    });
    connect(reset, &QPushButton::clicked, this, [this] {
        ConstructLooks::Look fresh;
        fresh.name = name_edit->text();
        fresh.author = author_edit->text();
        LoadInto(fresh);
    });
    connect(preview, &QPushButton::clicked, this, [this] { Preview(); });
    connect(save, &QPushButton::clicked, this, [this] { SaveAndAccept(); });
    connect(edit_window, &QPushButton::clicked, this, [this] {
        if (SaveAndAccept()) {
            ConstructLooks::RequestEditMode(ConstructLooks::ThemeValueFor(look));
            QMessageBox::information(parentWidget(), tr("Edit on Window"),
                                     tr("The look was saved. Edit Look starts on the main window "
                                        "when you close Settings."));
        }
    });
    connect(cancel, &QPushButton::clicked, this, &QDialog::reject);
    connect(this, &QDialog::finished, this, [this](int result) {
        if (result != QDialog::Accepted) {
            RestoreTheme();
        }
    });

    LoadInto(look);
}

ConfigureLookDialog::~ConfigureLookDialog() = default;

QPushButton* ConfigureLookDialog::AddColorButton(const QString& label, QColor* color,
                                                 QFormLayout* form) {
    auto* button = new QPushButton;
    button->setMinimumWidth(140);
    connect(button, &QPushButton::clicked, this, [this, button, color, label] {
        const QColor chosen = QColorDialog::getColor(*color, this, label);
        if (chosen.isValid()) {
            *color = chosen;
            UpdateSwatch(button, chosen);
        }
    });
    form->addRow(label, button);
    return button;
}

void ConfigureLookDialog::UpdateSwatch(QPushButton* button, const QColor& color) {
    const QColor ink = color.lightnessF() > 0.55 ? QColor(Qt::black) : QColor(Qt::white);
    button->setText(color.name().toUpper());
    button->setStyleSheet(QStringLiteral("QPushButton { background: %1; color: %2; border: 1px solid "
                                         "#888; padding: 4px; }")
                              .arg(color.name(), ink.name()));
}

bool ConfigureLookDialog::PickImage(QByteArray* target, const QString& title) {
    const QString path = QFileDialog::getOpenFileName(
        this, title, QString(), tr("Pictures (*.png *.jpg *.jpeg *.webp *.bmp *.gif)"));
    if (path.isEmpty()) {
        return false;
    }
    QFile file(path);
    if (!file.open(QFile::ReadOnly) || file.size() > 15LL * 1024 * 1024) {
        QMessageBox::warning(this, title, tr("Pick a picture smaller than 15 MB."));
        return false;
    }
    const QByteArray bytes = file.readAll();
    if (QImage::fromData(bytes).isNull()) {
        QMessageBox::warning(this, title, tr("That file is not a picture Construct can read."));
        return false;
    }
    *target = bytes;
    return true;
}

void ConfigureLookDialog::UpdateImageLabels() {
    const auto describe = [](const QByteArray& bytes) {
        if (bytes.isEmpty()) {
            return tr("(none)");
        }
        const QImage image = QImage::fromData(bytes);
        return tr("%1 x %2%3, %4 KB")
            .arg(image.width())
            .arg(image.height())
            .arg(bytes.startsWith("GIF8") ? tr(" (animated GIF plays)") : QString())
            .arg(bytes.size() / 1024);
    };
    bg_image_label->setText(describe(bg_image));
    int texts = 0;
    for (const auto& item : items) {
        texts += item.kind == ConstructLooks::LookItem::Kind::Text ? 1 : 0;
    }
    items_label->setText(tr("%1 text, %2 stickers").arg(texts).arg(items.size() - texts));
}

void ConfigureLookDialog::LoadInto(const ConstructLooks::Look& l) {
    name_edit->setText(l.name);
    author_edit->setText(l.author);
    const int base_index = base_combo->findData(l.base);
    base_combo->setCurrentIndex(base_index >= 0 ? base_index : base_combo->findData(QStringLiteral("construct")));
    background = l.background;
    panel = l.panel;
    text = l.text;
    accent = l.accent;
    glow = l.glow;
    ribbon_color = l.ribbon_color;
    UpdateSwatch(background_button, background);
    UpdateSwatch(panel_button, panel);
    UpdateSwatch(text_button, text);
    UpdateSwatch(accent_button, accent);
    UpdateSwatch(glow_button, glow);
    UpdateSwatch(ribbon_color_button, ribbon_color);
    ribbons_check->setChecked(l.ribbons);
    top_check->setChecked(l.ribbon_top);
    bottom_check->setChecked(l.ribbon_bottom);
    secrets_check->setChecked(l.secret_messages);
    speed_slider->setValue(static_cast<int>(l.ribbon_speed));
    top_messages_edit->setPlainText(l.top_messages.join(QLatin1Char('\n')));
    bottom_messages_edit->setPlainText(l.bottom_messages.join(QLatin1Char('\n')));
    bg_image = l.bg_image;
    items = l.items;
    SelectData(fit_combo, l.bg_fit);
    opacity_slider->setValue(l.bg_opacity);
    custom_font_check->setChecked(!l.font_family.isEmpty());
    font_combo->setEnabled(!l.font_family.isEmpty());
    if (!l.font_family.isEmpty()) {
        font_combo->setCurrentFont(QFont(l.font_family));
    }
    font_size_spin->setValue(l.font_size);
    corner_spin->setValue(l.corner_radius);
    extra_edit->setPlainText(l.extra_qss);
    UpdateImageLabels();
}

ConstructLooks::Look ConfigureLookDialog::Current() const {
    ConstructLooks::Look l = look;
    l.name = name_edit->text().trimmed().isEmpty() ? tr("My look") : name_edit->text().trimmed();
    l.author = author_edit->text().trimmed();
    l.base = base_combo->currentData().toString();
    l.background = background;
    l.panel = panel;
    l.text = text;
    l.accent = accent;
    l.glow = glow;
    l.ribbons = ribbons_check->isChecked();
    l.ribbon_top = top_check->isChecked();
    l.ribbon_bottom = bottom_check->isChecked();
    l.secret_messages = secrets_check->isChecked();
    l.ribbon_speed = speed_slider->value();
    l.ribbon_color = ribbon_color;
    l.top_messages = Lines(top_messages_edit);
    l.bottom_messages = Lines(bottom_messages_edit);
    l.bg_image = bg_image;
    l.bg_fit = fit_combo->currentData().toString();
    l.bg_opacity = opacity_slider->value();
    l.items = items;
    l.font_family = custom_font_check->isChecked() ? font_combo->currentFont().family() : QString();
    l.font_size = font_size_spin->value();
    l.corner_radius = corner_spin->value();
    l.extra_qss = extra_edit->toPlainText();
    return l;
}

void ConfigureLookDialog::Preview() {
    // Preview through a temporary look file, so it goes through exactly the same path as a saved
    // look (messages are cleaned the same way when it is read back).
    ConstructLooks::Look l = Current();
    l.file_name = QStringLiteral(".preview") + QString::fromLatin1(ConstructLooks::FileSuffix);
    if (!ConstructLooks::WriteLookFile(l, ConstructLooks::LooksDir() + QLatin1Char('/') + l.file_name)) {
        return;
    }
    const QString theme = ConstructLooks::ThemeValueFor(l);
    qApp->setStyleSheet(ConstructLooks::StyleSheetFor(theme));
    ConstructLooks::ApplyRibbonStyle(theme);
    previewed = true;
}

void ConfigureLookDialog::RestoreTheme() {
    if (!previewed) {
        return;
    }
    QFile::remove(ConstructLooks::LooksDir() + QStringLiteral("/.preview") +
                  QString::fromLatin1(ConstructLooks::FileSuffix));
    qApp->setStyleSheet(ConstructLooks::StyleSheetFor(restore_theme));
    ConstructLooks::ApplyRibbonStyle(restore_theme);
    previewed = false;
}

bool ConfigureLookDialog::SaveAndAccept() {
    ConstructLooks::Look l = Current();
    // A new name gets a new file, so saving never overwrites a different look by accident.
    if (l.name != look.name) {
        l.file_name.clear();
    }
    if (l.file_name.isEmpty()) {
        l.file_name = ConstructLooks::FileNameFor(l.name);
        if (QFile::exists(ConstructLooks::LooksDir() + QLatin1Char('/') + l.file_name) &&
            QMessageBox::question(this, tr("Customize Look"),
                                  tr("A look called \"%1\" already exists. Replace it?").arg(l.name)) !=
                QMessageBox::Yes) {
            return false;
        }
    }
    QString error;
    if (!ConstructLooks::SaveLook(l, &error)) {
        QMessageBox::warning(this, tr("Customize Look"), tr("Could not save the look:\n%1").arg(error));
        return false;
    }
    RestoreTheme();
    look = l;
    accept();
    return true;
}

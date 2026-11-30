// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <QByteArray>
#include <QDialog>
#include <QElapsedTimer>
#include <QPixmap>
#include <QProgressBar>
#include <QWidget>

#include "common/common_types.h"
#include "core/file_sys/nup_writer.h"

class QCheckBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QRadioButton;
class QTimer;
class QToolButton;

// Construct: the progress bar of the NUP progress window. It fills continuously from 0 to 100 %:
// between progress reports it keeps moving at the measured speed (never past what is plausible,
// never backwards) and finishes at 100 %. Drawn in Construct's colours: a dark stone track with a
// thin gold border, a glowing teal fill with a moving shimmer and the percentage in the middle.
// With range 0..0 it shows a sweeping busy band.
class ConstructProgressBar : public QProgressBar {
public:
    explicit ConstructProgressBar(QWidget* parent = nullptr);

    // The real progress (0..maximum()) from the latest report.
    void SetTarget(int value);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    void Step();

    QTimer* animation;
    QElapsedTimer clock;
    double shown = 0.0;      // what is drawn
    double target = 0.0;     // latest real progress
    double target_ms = 0.0;  // when it arrived
    double rate = 0.0;       // measured progress units per millisecond
    double last_step = 0.0;  // size of the latest report's jump (how far ahead to allow)
    double phase = 0.0;
};

// Square preview that accepts an image dropped on it or chosen with a click.
class IconDropZone : public QWidget {
    Q_OBJECT
public:
    explicit IconDropZone(int size, QWidget* parent = nullptr);

    void SetIcon(const QPixmap& icon);

signals:
    void FileDropped(const QString& path);
    void Clicked();

protected:
    void paintEvent(QPaintEvent* event) override;
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dragLeaveEvent(QDragLeaveEvent* event) override;
    void dropEvent(QDropEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void enterEvent(QEnterEvent* event) override;
    void leaveEvent(QEvent* event) override;

private:
    QPixmap icon;
    bool dragging = false;
    bool hovered = false;
};

// Asks for the metadata a NUP is written with and for the conversion options.
class NupMetadataDialog : public QDialog {
    Q_OBJECT
public:
    NupMetadataDialog(const std::filesystem::path& source, const std::filesystem::path& archive,
                      u64 needed_bytes, u64 available_bytes, QWidget* parent = nullptr);
    ~NupMetadataDialog() override;

    // Empty fields keep what the dump supplies.
    FileSys::Nup::Metadata Metadata() const;
    bool DeleteSources() const;
    // What the summary shows: the name entered and the icon that will be stored.
    QString DisplayName() const;
    QPixmap CurrentIcon() const;

private:
    void ChooseIcon();
    void SetIconFromFile(const QString& path);
    void ResetIcon();
    void UpdateIconPreview();
    void UpdateVersionEnabled();

    FileSys::Nup::Metadata detected;
    QByteArray custom_icon;
    QPixmap current_icon;

    IconDropZone* icon_preview;
    QLabel* icon_hint;
    QPushButton* reset_icon;
    QLineEdit* name_edit;
    QLineEdit* publisher_edit;
    QRadioButton* version_auto;
    QRadioButton* version_manual;
    QLineEdit* version_edit;
    QCheckBox* low_storage;
};

// Edits the default-language metadata of an existing NUP in place.
class NupEditDialog : public QDialog {
    Q_OBJECT
public:
    explicit NupEditDialog(const std::filesystem::path& archive, QWidget* parent = nullptr);
    ~NupEditDialog() override;

    FileSys::Nup::MetadataEdit Edit() const;
    QString DisplayName() const;
    QPixmap CurrentIcon() const;

private:
    void ChooseIcon();
    void SetIconFromFile(const QString& path);
    void ClearIcon();
    void UpdateIconPreview();

    FileSys::Nup::Metadata current;
    QByteArray custom_icon;
    bool remove_icon = false;
    QPixmap current_icon;

    IconDropZone* icon_preview;
    QLabel* icon_hint;
    QPushButton* clear_icon;
    QLineEdit* name_edit;
    QLineEdit* publisher_edit;
    QLineEdit* version_edit;
    QToolButton* localized_toggle;
    QWidget* localized_panel;
    std::vector<std::pair<std::string, QLineEdit*>> localized_edits;
};

// Shown while a conversion runs. The bar spans the dialog; the labels show what is being
// converted, how much is done and a rough time remaining.
class NupProgressDialog : public QDialog {
    Q_OBJECT
public:
    NupProgressDialog(const QString& operation, const QString& title, const QPixmap& icon,
                      QWidget* parent = nullptr);

    void SetProgress(const FileSys::Nup::PackProgress& progress);
    void SetCancelling();
    // Closes the dialog without treating it as a cancel request.
    void Finish();

signals:
    void CancelRequested();

protected:
    void closeEvent(QCloseEvent* event) override;
    void reject() override;

private:
    QLabel* status;
    QLabel* details;
    ConstructProgressBar* bar;
    QPushButton* cancel;
    QElapsedTimer timer;
    bool cancelling = false;
    bool finished = false;
};
